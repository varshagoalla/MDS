import os
import json
from pathlib import Path
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import CLIPModel, CLIPProcessor
from tqdm import tqdm
import argparse
import numpy as np
from dataset import ArxivCapDataset, ImageNetValDataset, ImageNetConstraint, ImageNetValCollate
from evaluate_all_checkpoints import evaluate_arxivcap_retrieval, evaluate_imagenet_accuracy
from model import CLIPWrapper

def convert_to_python_types(obj):
    """Recursively convert numpy/torch types to Python native types for JSON"""
    if isinstance(obj, dict):
        return {k: convert_to_python_types(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [convert_to_python_types(item) for item in obj]
    elif isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif hasattr(obj, 'item'):  # torch/numpy scalar
        return obj.item()
    else:
        return obj


class SogCLR_Penalty(nn.Module):
    """SogCLR penalty loss with proper MDS constraint handling"""
    
    def __init__(self, N=20000, num_ct_class=100, gamma2=0.8, temperature=0.07,
                 beta=200, tau=0.1, total_epoch=5, cosine=False,
                 world_size=1, rank=0, h_negatives=1,
                 enable_surrogate=False, surrogate_c=1.0, device='cpu',
                 synset_to_global_idx=None):
        
        super(SogCLR_Penalty, self).__init__()
        self.world_size = world_size
        self.rank = rank    
        self.total_epoch = total_epoch
        self.eps = torch.finfo(torch.float32).eps
        self.enable_surrogate = enable_surrogate
        self.c = surrogate_c
        self.device = device
        
        # SogCLR parameters
        self.s_I = torch.zeros(N)
        self.s_T = torch.zeros(N)
        self.gamma1 = 0.8
        self.temperature = temperature
        self.h_negatives = h_negatives
        
        # Constraint parameters
        self.tau = tau
        self.beta = beta
        self.cosine = cosine
        self.u = torch.zeros(num_ct_class).to(device)
        self.gamma2 = gamma2
        
        # Mapping from synset to global index
        self.synset_to_global_idx = synset_to_global_idx
        
        # Track statistics
        self.classes_per_batch = []
    
    def _sqh(self, x):
        return torch.max(torch.zeros_like(x), x + self.c) ** 2
    
    def forward(self, image_features, text_features, image_ids, text_ids, slabel, epoch,
                img_feas_c, txt_feas_c_all_1000, local_indices, synsets, index_c, last_loss_c):
        """
        Expects all 100 classes in every batch
        
        Args:
            img_feas_c: [num_classes * samples_per_class, 512] - [300, 512] for 100 classes × 3 samples
            local_indices: [num_classes * samples_per_class] - should contain all 100 classes
        """
        device = image_features.device
        
        unique_classes = local_indices.unique()
        num_unique = len(unique_classes)
        self.classes_per_batch.append(num_unique)
        
        if num_unique != self.u.shape[0]:
            print(f"Only {num_unique}/{self.u.shape[0]} classes in batch!")
            print(f"Missing classes: {set(range(self.u.shape[0])) - set(unique_classes.cpu().numpy())}")
        
        # Contrastive loss (SogCLR)
        sim = torch.einsum('i d, j d -> i j', image_features, text_features)
        diag_sim = torch.diagonal(sim)
        batch_size = sim.shape[0]
        
        rows = torch.arange(batch_size, device=sim.device).unsqueeze(1).expand(batch_size, batch_size)
        cols = torch.arange(batch_size, device=sim.device).unsqueeze(0).expand(batch_size, batch_size)
        off_diag_mask = (rows != cols)
        
        image_diffs = (sim - diag_sim[:, None])[off_diag_mask].view(batch_size, batch_size-1)
        text_diffs = (sim - diag_sim[None, :])[off_diag_mask].view(batch_size, batch_size-1).t()
        
        if self.enable_surrogate:
            image_diffs = self._sqh(image_diffs)
            text_diffs = self._sqh(text_diffs)
        
        image_diffs_d_temps = (image_diffs / self.temperature).clone().detach_()
        text_diffs_d_temps = (text_diffs / self.temperature).clone().detach_()
        
        exp_image_diffs = torch.exp(image_diffs_d_temps)
        exp_text_diffs = torch.exp(text_diffs_d_temps)
        
        g_I = torch.mean(exp_image_diffs, dim=1, keepdim=True).detach()
        g_T = torch.mean(exp_text_diffs, dim=0, keepdim=True).detach()
        
        if epoch == 0:
            s_I = g_I
            s_T = g_T
        else:
            s_I = (1.0-self.gamma1) * self.s_I[image_ids].to(device) + self.gamma1 * g_I.squeeze()
            s_T = (1.0-self.gamma1) * self.s_T[text_ids].to(device) + self.gamma1 * g_T.squeeze()
            s_I = s_I.reshape(g_I.shape)
            s_T = s_T.reshape(g_T.shape)
        
        self.s_I[image_ids] = s_I.squeeze().cpu()
        self.s_T[text_ids] = s_T.squeeze().cpu()
        
        weights_image = exp_image_diffs / (s_I + self.eps)
        weights_text = exp_text_diffs / (s_T + self.eps)
        
        image_loss = torch.mean(weights_image * image_diffs, dim=1, keepdim=True)
        text_loss = torch.mean(weights_text * text_diffs, dim=0, keepdim=True)
        contrastive_loss = image_loss.mean() + text_loss.mean()
        
        # Constraint loss - classify against all 1000 classes
        logits_per_image = 1/self.tau * img_feas_c @ txt_feas_c_all_1000.T  # [batch, 1000]
        
        # Get true global labels
        true_global_labels = torch.tensor(
            [self.synset_to_global_idx[synset] for synset in synsets],
            device=device, dtype=torch.long
        )
        
        # Compute per-sample cross-entropy
        ce_loss = F.cross_entropy(logits_per_image, true_global_labels, reduction='none')
        
        # Aggregate by class 
        unique_local_labels, labels_count = local_indices.unique(dim=0, return_counts=True)
        sum_by_cls = torch.zeros(self.u.shape[0], device=device).scatter_add_(0, local_indices, ce_loss)
        mean_by_cls = sum_by_cls[unique_local_labels] / labels_count.float()
        
        sum_by_cls_last = torch.zeros(self.u.shape[0], device=device).scatter_add_(0, local_indices, last_loss_c)
        mean_by_cls_last = sum_by_cls_last[unique_local_labels] / labels_count.float()
        constraint_value = mean_by_cls - mean_by_cls_last
        
        # Update u for all classes present in batch
        if self.u[unique_local_labels].sum() == 0:
            self.u[unique_local_labels] = constraint_value.detach()
        else:
            self.u[unique_local_labels] = (1-self.gamma2) * self.u[unique_local_labels] + self.gamma2 * constraint_value.detach()
        
        # Apply penalty
        if self.cosine:
            import math
            beta = self.beta * 0.5 * (1. + math.cos(math.pi + math.pi * ((epoch+1)/self.total_epoch)))
        else:
            beta = self.beta
        
        constraint_loss = torch.maximum(beta * self.u[unique_local_labels],
                                       torch.zeros_like(mean_by_cls)).detach() * mean_by_cls * self.tau
        # print(f" Epoch {epoch}: Contrastive Loss = {contrastive_loss.item():.4f}, Constraint Loss = {constraint_loss.mean().item():.4f}")
        total_loss = contrastive_loss + constraint_loss.mean()    
        return total_loss, contrastive_loss, constraint_loss.mean()
    
    def get_coverage_stats(self):
        """Return statistics about class coverage in batches"""
        if not self.classes_per_batch:
            return "No batches processed yet"
        
        return {
            'mean_classes_per_batch': np.mean(self.classes_per_batch),
            'min_classes_per_batch': np.min(self.classes_per_batch),
            'max_classes_per_batch': np.max(self.classes_per_batch),
            'total_batches': len(self.classes_per_batch)
        }
    



def train_arxivcap_with_constraints(args):
    """Main training function with MDS constraints"""
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load ArxivCap dataset
    print("Loading ArxivCap dataset")
    arxivcap_train = ArxivCapDataset(
        location=args.arxivcap_dir,
        batch_size=args.batch_size,
        num_workers=args.workers,
        mode='train',
        model_name=args.model_name
    )
    
    arxivcap_val = ArxivCapDataset(
        location=args.arxivcap_dir,
        batch_size=args.batch_size,
        num_workers=args.workers,
        mode='val',
        model_name=args.model_name
    )
    
    # Load ImageNet constraint dataset with auto-iteration matching
    print("Loading ImageNet constraint dataset")
    imagenet_constraint = ImageNetConstraint(
        control_size=args.control_size,
        location=args.imagenet_train_dir,
        batch_size=args.batch_size,
        samples_per_class=args.samples_per_class,  # Changed from ct_batch_size
        num_workers=args.workers,
        degraded_100_file=args.degraded_100_file,
        model_name=args.model_name,
        target_dataset_size=len(arxivcap_train),  # Auto-calculate iterations
        target_batch_size=args.batch_size
    )
    
    # Load full ImageNet mapping for validation
    print("Loading ImageNet validation dataset")
    full_mapping_file = args.imagenet_val_dir + '/../imagenet_classes_mapping.json'
    if not os.path.exists(full_mapping_file):
        print(f"{full_mapping_file} not found, using default mapping")
        # Create default mapping
        full_mapping = {f"n{i:08d}": f"class_{i}" for i in range(1000)}
        with open(full_mapping_file, 'w') as f:
            json.dump(full_mapping, f)
    
    imagenet_val_dataset = ImageNetValDataset(
        val_dir=args.imagenet_val_dir,
        full_imagenet_mapping_file=full_mapping_file,
        model_name=args.model_name
    )
    
    # Create val dataloader
    imagenet_val_collate = ImageNetValCollate(imagenet_val_dataset.processor)
    
    imagenet_val_loader = DataLoader(
        imagenet_val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        collate_fn=imagenet_val_collate
    )
    
    # Get dataloaders
    ft_dataloader = arxivcap_train.train_loader
    ct_dataloader = imagenet_constraint.train_loader
    arxivcap_train_eval_dataloader = DataLoader(
        arxivcap_train,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        collate_fn=arxivcap_train.collate_fn
    )
    arxivcap_val_dataloader = arxivcap_val.train_loader
    
    # Compute number of batches
    num_batches = max(len(ft_dataloader), len(ct_dataloader))
    print(f"Training Configuration:")
    print(f"ArxivCap batches: {len(ft_dataloader)}")
    print(f"Constraint batches: {len(ct_dataloader)}")
    print(f"Total iterations per epoch: {num_batches}")
    print(f"Epochs: {args.epochs}")

    # Initialize model
    print("Initializing CLIP model")
    if args.resume:
        print(f"Resuming from checkpoint: {args.resume}")
        clip_model = CLIPWrapper(model_name=args.resume).to(device)
        print(f"Model loaded from {args.resume}")
    else:
        print("Initializing CLIP model")
        clip_model = CLIPWrapper(model_name=args.model_name).to(device)

    
    # Precompute text features for ALL 1000 ImageNet classes
    print("Precomputing text features for ImageNet classes")
    sorted_synsets = sorted(imagenet_val_dataset.synset_to_idx.keys())
    synset_to_global_idx = {synset: idx for idx, synset in enumerate(sorted_synsets)}
    
    all_class_names = [imagenet_val_dataset.idx_to_classname[idx] for idx in range(len(sorted_synsets))]
    all_class_texts = [f"a photo of a {name}" for name in all_class_names]
    
    with torch.no_grad():
        _, all_1000_text_features, _ = clip_model(None, all_class_texts)
        all_1000_text_features = all_1000_text_features.to(device)
    
    print(f"Precomputed text features shape: {all_1000_text_features.shape}")
    
    # Precompute initial losses for constraint samples
    print("Precomputing initial constraint losses")
    pre_losses = torch.zeros(len(imagenet_constraint))
    
    with torch.no_grad():
        for ct_batch in tqdm(ct_dataloader, desc="Computing initial losses"):
            ct_image, local_idx, synsets_batch, sample_idx = ct_batch
            ct_image = ct_image.to(device)
            
            ct_image_features, _, _ = clip_model(ct_image, None)
            logits = 1/args.tau * ct_image_features @ all_1000_text_features.T
            
            true_global_labels = torch.tensor(
                [synset_to_global_idx[synset] for synset in synsets_batch],
                device=device, dtype=torch.long
            )
            
            ce_loss = F.cross_entropy(logits, true_global_labels, reduction='none')
            pre_losses[sample_idx] = ce_loss.cpu()
    
    print(f"Initial losses computed: mean={pre_losses.mean():.4f}, std={pre_losses.std():.4f}")
    
    # Initialize loss function
    loss_fn = SogCLR_Penalty(
        N=len(arxivcap_train),
        num_ct_class=imagenet_constraint.num_classes,
        gamma2=args.gamma2,
        temperature=args.temperature,
        beta=args.beta,
        tau=args.tau,
        total_epoch=args.epochs,
        cosine=args.cosine,
        device=device,
        synset_to_global_idx=synset_to_global_idx
    )
    
    optimizer = torch.optim.AdamW(
        clip_model.parameters(),
        lr=args.peak_lr,
        weight_decay=args.wd
    )
    if args.resume:
        optimizer_path = os.path.join(args.resume, 'optimizer.pt')
        if os.path.exists(optimizer_path):
            optimizer.load_state_dict(torch.load(optimizer_path))
            print(f"Optimizer state loaded from {optimizer_path}")
    
    # Training loop
    print("Starting Training")
    if args.log_losses:
        loss_log_file = os.path.join(args.save_dir, 'training_losses.csv')
        os.makedirs(args.save_dir, exist_ok=True)
        
        # Create CSV header if starting from scratch
        if args.start_epoch == 0 and not os.path.exists(loss_log_file):
            with open(loss_log_file, 'w') as f:
                f.write('epoch,batch,contrastive_loss,constraint_loss,total_loss')
        
        loss_file = open(loss_log_file, 'a')
    
    
    for epoch in range(args.start_epoch, args.epochs):
        print(f"Epoch {epoch+1}/{args.epochs}")
        clip_model.train()
        epoch_loss_sum = 0
        
        ft_iterator = iter(ft_dataloader)
        ct_iterator = iter(ct_dataloader)
        
        pbar = tqdm(range(num_batches), desc=f"Epoch {epoch+1}")
        
        for i in pbar:
            # Get ArxivCap batch
            try:
                ft_batch = next(ft_iterator)
            except StopIteration:
                ft_iterator = iter(ft_dataloader)
                ft_batch = next(ft_iterator)
            
            ft_image, ft_text, image_ids, text_ids, label = ft_batch
            ft_image = ft_image.to(device)
            
            ft_image_features, ft_text_features, _ = clip_model(ft_image, ft_text)
            slabel = label
            
            # Get constraint batch
            try:
                ct_batch = next(ct_iterator)
            except StopIteration:
                ct_iterator = iter(ct_dataloader)
                ct_batch = next(ct_iterator)
            
            ct_image, local_idx, synsets_batch, sample_idx = ct_batch
            ct_image = ct_image.to(device)
            local_idx = local_idx.to(device)
            
            ct_image_features, _, _ = clip_model(ct_image, None)
            pre_loss_c = pre_losses[sample_idx].to(device)
            
            # Compute loss
            optimizer.zero_grad()
            
            total_loss, contrastive_loss, constraint_loss  = loss_fn(
                ft_image_features, ft_text_features,
                image_ids=image_ids, text_ids=text_ids,
                slabel=slabel, epoch=epoch,
                img_feas_c=ct_image_features,
                txt_feas_c_all_1000=all_1000_text_features,
                local_indices=local_idx,
                synsets=synsets_batch,
                index_c=sample_idx,
                last_loss_c=pre_loss_c
            )
            
            total_loss.backward()
            optimizer.step()
            

            # Log losses
            epoch_loss_sum += total_loss.item()
            if args.log_losses:
                loss_file.write(f'{epoch},{i},{contrastive_loss.item():.6f},{constraint_loss.item():.6f},{total_loss.item():.6f}\n')
                loss_file.flush()
            
            pbar.set_postfix({
                'total': f"{total_loss.item():.4f}",
                'contr': f"{contrastive_loss.item():.4f}",
                'const': f"{constraint_loss.item():.4f}"
            })
        
        avg_loss = epoch_loss_sum / num_batches
        
        # Get coverage statistics
        coverage_stats = loss_fn.get_coverage_stats()
        print(f"Epoch {epoch+1} Summary:")
        print(f"Avg Training Loss: {avg_loss:.4f}")
        print(f"Constraint Coverage: {coverage_stats}")

        # Save checkpoint
        save_path = os.path.join(args.save_dir, f'epoch_{epoch+1}')
        os.makedirs(save_path, exist_ok=True)
        
        clip_model.model.save_pretrained(save_path)
        clip_model.processor.save_pretrained(save_path)

        # Save optimizer state
        optimizer_path = os.path.join(save_path, 'optimizer.pt')
        torch.save(optimizer.state_dict(), optimizer_path)
        
        # Save epoch number
        epoch_info = {'epoch': epoch + 1, 'args': vars(args)}
        with open(os.path.join(save_path, 'training_info.json'), 'w') as f:
            json.dump(epoch_info, f, indent=2)
        
        # Evaluation
        
        retrieval_metrics_train = evaluate_arxivcap_retrieval(
            clip_model, arxivcap_train_eval_dataloader, device, split_name="Train"
        )
        retrieval_metrics_val = evaluate_arxivcap_retrieval(
            clip_model, arxivcap_val_dataloader, device, split_name="Val"
        )
        
        # Evaluation on ImageNet
        imagenet_metrics = evaluate_imagenet_accuracy(
            clip_model, imagenet_val_loader, all_1000_text_features, device
        )
        
       # Replace the metrics saving section with:
        metrics = {
            'epoch': epoch + 1,
            'training_loss': float(avg_loss),
            'constraint_coverage': convert_to_python_types(coverage_stats),
            'arxivcap_train': convert_to_python_types(retrieval_metrics_train),
            'arxivcap_val': convert_to_python_types(retrieval_metrics_val),
            'imagenet': convert_to_python_types(imagenet_metrics)
        }

        with open(os.path.join(save_path, 'metrics.json'), 'w') as f:
            json.dump(metrics, f, indent=2)

        # Also convert per_class_acc
        per_class_acc_converted = {
            str(k): float(v) for k, v in imagenet_metrics['per_class_acc'].items()
        }

        with open(os.path.join(save_path, 'per_class_accuracy.json'), 'w') as f:
            json.dump(per_class_acc_converted, f, indent=2)
                
        # Print epoch summar        print("\n" + "="*80)
        print(f"EPOCH {epoch+1} SUMMARY")
        print(f"Training Loss: {avg_loss:.4f}")
        print(f"ArxivCap Train:")
        print(f"I2T - R@1: {retrieval_metrics_train['i2t_r1']:.2f}%, R@5: {retrieval_metrics_train['i2t_r5']:.2f}%, R@10: {retrieval_metrics_train['i2t_r10']:.2f}%")
        print(f"T2I - R@1: {retrieval_metrics_train['t2i_r1']:.2f}%, R@5: {retrieval_metrics_train['t2i_r5']:.2f}%, R@10: {retrieval_metrics_train['t2i_r10']:.2f}%")
        print(f"ArxivCap Val:")
        print(f"I2T - R@1: {retrieval_metrics_val['i2t_r1']:.2f}%, R@5: {retrieval_metrics_val['i2t_r5']:.2f}%, R@10: {retrieval_metrics_val['i2t_r10']:.2f}%")
        print(f"T2I - R@1: {retrieval_metrics_val['t2i_r1']:.2f}%, R@5: {retrieval_metrics_val['t2i_r5']:.2f}%, R@10: {retrieval_metrics_val['t2i_r10']:.2f}%")
        print(f"ImageNet (Top 100 Degraded):")
        print(f"Top-1: {imagenet_metrics['top1_acc']:.2f}%, Top-5: {imagenet_metrics['top5_acc']:.2f}%, Top-10: {imagenet_metrics['top10_acc']:.2f}%")
        print(f"Avg Per-Class: {imagenet_metrics['avg_per_class_acc']:.2f}%")

        print(f"Saved checkpoint to {save_path}")

    if args.log_losses:
        loss_file.close()
        print(f"Loss log saved to: {loss_log_file}")
    

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train ArxivCap with MDS constraints (FIXED)')
    
    # Model
    parser.add_argument('--model_name', type=str, default='openai/clip-vit-base-patch32')
    
    # Data
    parser.add_argument('--arxivcap_dir', type=str, default='../arxivcap_splits')
    parser.add_argument('--imagenet_train_dir', type=str, required=True,
                       help='Path to ImageNet train directory')
    parser.add_argument('--imagenet_val_dir', type=str, required=True,
                       help='Path to ImageNet val directory')
    parser.add_argument('--degraded_100_file', type=str, default='../top_100_most_degraded.csv',
                       help='CSV file with top 100 most degraded classes')
    parser.add_argument('--control_size', type=int, default=1000,
                       help='Max samples per class for constraint dataset')
    # Resume training
    parser.add_argument('--resume', type=str, default=None,
                       help='Path to checkpoint to resume from (e.g., ./checkpoints/epoch_1)')
    parser.add_argument('--start_epoch', type=int, default=0,
                       help='Starting epoch number (used with --resume)')
    
    # Loss logging
    parser.add_argument('--log_losses', action='store_true',
                       help='Save loss values for each batch to CSV file')
    
    # Training
    parser.add_argument('--batch_size', type=int, default=64,
                       help='Batch size for target task')
    parser.add_argument('--samples_per_class', type=int, default=3,
                       help='Number of samples per class in constraint batch (|Bk|)')
    parser.add_argument('--lr', type=float, default=5e-6)
    parser.add_argument('--wd', type=float, default=0.1)
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--workers', type=int, default=0)
    
    # Loss
    parser.add_argument('--temperature', type=float, default=0.07)
    parser.add_argument('--tau', type=float, default=0.1)
    parser.add_argument('--beta', type=int, default=200)
    parser.add_argument('--gamma2', type=float, default=0.8)
    parser.add_argument('--cosine', action='store_true', default=False)
    
    # Save
    parser.add_argument('--save_dir', type=str, default='./checkpoints_arxivcap_mds_fixed')
    
    args = parser.parse_args()
    
    print("MDS Training Configuration")
    print(f"Target batch size: {args.batch_size}")
    print(f"Samples per class (|Bk|): {args.samples_per_class}")
    print(f"Constraint batch size: {100 * args.samples_per_class}")
    print(f"Learning rate: {args.lr}")
    print(f"Epochs: {args.epochs}")
    print(f"Beta: {args.beta}")
    print(f"Gamma2: {args.gamma2}")

    train_arxivcap_with_constraints(args)