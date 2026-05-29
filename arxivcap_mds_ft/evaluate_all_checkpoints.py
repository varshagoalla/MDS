import os
import json
from pathlib import Path
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import CLIPModel, CLIPProcessor
from tqdm import tqdm
import argparse
import numpy as np
import pandas as pd
from dataset import ImageNetValDataset, ImageNetValCollate, ArxivCapDataset
from model import CLIPWrapper

def evaluate_arxivcap_retrieval(model, val_loader, device, split_name="Val"):
    """Evaluate image-to-text and text-to-image retrieval"""
    model.eval()
    
    all_image_features = []
    all_text_features = []

    print(f"Evaluating ArxivCap Retrieval {split_name}")
    
    with torch.no_grad():
        for batch in tqdm(val_loader, desc="Computing embeddings"):
            images, texts, _, _, _ = batch
            images = images.to(device)
            
            img_feats, txt_feats, _ = model(images, texts)
            
            all_image_features.append(img_feats.cpu())
            all_text_features.append(txt_feats.cpu())
    
    image_features = torch.cat(all_image_features, dim=0)
    text_features = torch.cat(all_text_features, dim=0)
    
    N = len(image_features)
    similarity = image_features @ text_features.t()
    
    # Image-to-Text Retrieval
    i2t_ranks = []
    for i in range(N):
        sims = similarity[i]
        sorted_indices = torch.argsort(sims, descending=True)
        rank = (sorted_indices == i).nonzero(as_tuple=True)[0].item()
        i2t_ranks.append(rank)
    
    i2t_ranks = torch.tensor(i2t_ranks)
    
    i2t_r1 = (i2t_ranks < 1).float().mean().item() * 100
    i2t_r5 = (i2t_ranks < 5).float().mean().item() * 100
    i2t_r10 = (i2t_ranks < 10).float().mean().item() * 100
    i2t_median = i2t_ranks.float().median().item()
    i2t_mean = i2t_ranks.float().mean().item()
    
    # Text-to-Image Retrieval
    t2i_ranks = []
    for i in range(N):
        sims = similarity[:, i]
        sorted_indices = torch.argsort(sims, descending=True)
        rank = (sorted_indices == i).nonzero(as_tuple=True)[0].item()
        t2i_ranks.append(rank)
    
    t2i_ranks = torch.tensor(t2i_ranks)
    
    t2i_r1 = (t2i_ranks < 1).float().mean().item() * 100
    t2i_r5 = (t2i_ranks < 5).float().mean().item() * 100
    t2i_r10 = (t2i_ranks < 10).float().mean().item() * 100
    t2i_median = t2i_ranks.float().median().item()
    t2i_mean = t2i_ranks.float().mean().item()
    
    print(f"Image-to-Text Retrieval:")
    print(f"R@1:  {i2t_r1:.2f}%")
    print(f"R@5:  {i2t_r5:.2f}%")
    print(f"R@10: {i2t_r10:.2f}%")
    print(f"Median Rank: {i2t_median:.1f}")
    print(f"Mean Rank:   {i2t_mean:.1f}")
    
    print(f"Text-to-Image Retrieval:")
    print(f"R@1:  {t2i_r1:.2f}%")
    print(f"R@5:  {t2i_r5:.2f}%")
    print(f"R@10: {t2i_r10:.2f}%")
    print(f"Median Rank: {t2i_median:.1f}")
    print(f"Mean Rank:   {t2i_mean:.1f}")
    
    model.train()
    
    return {
        'i2t_r1': i2t_r1, 'i2t_r5': i2t_r5, 'i2t_r10': i2t_r10,
        'i2t_median_rank': i2t_median, 'i2t_mean_rank': i2t_mean,
        't2i_r1': t2i_r1, 't2i_r5': t2i_r5, 't2i_r10': t2i_r10,
        't2i_median_rank': t2i_median, 't2i_mean_rank': t2i_mean
    }


def evaluate_imagenet_accuracy(model, val_loader, text_features, device):
    """Evaluate classification accuracy with Top-1, Top-5, Top-10"""
    model.eval()
    print("Evaluating ImageNet Classification")
    
    all_preds_top1 = []
    all_preds_top5 = []
    all_preds_top10 = []
    all_labels = []
    all_class_names = []
    
    with torch.no_grad():
        for images, labels, class_names in tqdm(val_loader, desc="Evaluating"):
            images = images.to(device)
            labels = labels.to(device)
            
            img_feats, _, _ = model(images, None)
            
            logits = img_feats @ text_features.t()
            
            # Top-1
            preds_top1 = logits.argmax(dim=1)
            all_preds_top1.append(preds_top1.cpu())
            
            # Top-5
            preds_top5 = logits.topk(5, dim=1)[1]
            all_preds_top5.append(preds_top5.cpu())
            
            # Top-10
            preds_top10 = logits.topk(10, dim=1)[1]
            all_preds_top10.append(preds_top10.cpu())
            
            all_labels.append(labels.cpu())
            all_class_names.extend(class_names)
    
    # Concatenate all predictions
    all_preds_top1 = torch.cat(all_preds_top1)
    all_preds_top5 = torch.cat(all_preds_top5)
    all_preds_top10 = torch.cat(all_preds_top10)
    all_labels = torch.cat(all_labels)
    
    # Calculate Top-1 accuracy
    top1_correct = (all_preds_top1 == all_labels).sum().item()
    top1_acc = 100 * top1_correct / len(all_labels)
    
    # Calculate Top-5 accuracy
    top5_correct = (all_preds_top5 == all_labels.unsqueeze(1)).any(dim=1).sum().item()
    top5_acc = 100 * top5_correct / len(all_labels)
    
    # Calculate Top-10 accuracy
    top10_correct = (all_preds_top10 == all_labels.unsqueeze(1)).any(dim=1).sum().item()
    top10_acc = 100 * top10_correct / len(all_labels)
    
    print(f"Top-1 Accuracy:  {top1_acc:.2f}%")
    print(f"Top-5 Accuracy:  {top5_acc:.2f}%")
    print(f"Top-10 Accuracy: {top10_acc:.2f}%")
    
    model.train()
    
    return {
        'top1_acc': top1_acc,
        'top5_acc': top5_acc,
        'top10_acc': top10_acc,
        'all_preds_top1': all_preds_top1,
        'all_preds_top5': all_preds_top5,
        'all_preds_top10': all_preds_top10,
        'all_labels': all_labels
    }


def compute_degraded_metrics(full_metrics, degraded_class_indices):
    """Compute Top-1/5/10 metrics for degraded classes from full predictions"""
    
    all_preds_top1 = full_metrics['all_preds_top1']
    all_preds_top5 = full_metrics['all_preds_top5']
    all_preds_top10 = full_metrics['all_preds_top10']
    all_labels = full_metrics['all_labels']
    
    # Filter to only degraded class samples
    degraded_mask = torch.tensor([label.item() in degraded_class_indices for label in all_labels])
    
    filtered_preds_top1 = all_preds_top1[degraded_mask]
    filtered_preds_top5 = all_preds_top5[degraded_mask]
    filtered_preds_top10 = all_preds_top10[degraded_mask]
    filtered_labels = all_labels[degraded_mask]
    
    # Calculate Top-1 accuracy
    top1_correct = (filtered_preds_top1 == filtered_labels).sum().item()
    top1_acc = 100 * top1_correct / len(filtered_labels)
    
    # Calculate Top-5 accuracy
    top5_correct = (filtered_preds_top5 == filtered_labels.unsqueeze(1)).any(dim=1).sum().item()
    top5_acc = 100 * top5_correct / len(filtered_labels)
    
    # Calculate Top-10 accuracy
    top10_correct = (filtered_preds_top10 == filtered_labels.unsqueeze(1)).any(dim=1).sum().item()
    top10_acc = 100 * top10_correct / len(filtered_labels)
    
    print(f"Top 100 Degraded Classes:")
    print(f"Top-1:  {top1_acc:.2f}%")
    print(f"Top-5:  {top5_acc:.2f}%")
    print(f"Top-10: {top10_acc:.2f}%")
    
    return {
        'top1_acc': top1_acc,
        'top5_acc': top5_acc,
        'top10_acc': top10_acc
    }


def evaluate_all_checkpoints(args):
    """Evaluate all checkpoints"""
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Set tokenizers parallelism
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    
    # Load degraded classes
    degraded_df = pd.read_csv(args.degraded_100_file)
    degraded_class_indices = set(degraded_df['Class_Index'].tolist())
    print(f"Loaded {len(degraded_class_indices)} degraded class indices")
    
    # Setup ImageNet mapping file
    full_mapping_file = args.imagenet_val_dir + '/../imagenet_classes_mapping.json'
    if not os.path.exists(full_mapping_file):
        imagenet_val_dir = Path(args.imagenet_val_dir)
        synsets = sorted([d.name for d in imagenet_val_dir.iterdir() if d.is_dir()])
        full_mapping = {synset: synset for synset in synsets}
        with open(full_mapping_file, 'w') as f:
            json.dump(full_mapping, f)
    
    all_results = []
    
    # Evaluate each checkpoint
    for epoch in range(1, args.num_epochs + 1):
        print(f"Evaluating epoch {epoch}")
        
        checkpoint_path = os.path.join(args.checkpoint_dir, f'epoch_{epoch}')
        
        if not os.path.exists(checkpoint_path):
            print(f"Checkpoint not found at {checkpoint_path}")
            continue
        

        clip_model = CLIPWrapper(model_name=checkpoint_path).to(device)
        
        arxivcap_train = ArxivCapDataset(
            location=args.arxivcap_dir,
            batch_size=args.batch_size,
            num_workers=args.workers,
            mode='train',
            model_name=checkpoint_path
        )
        
        arxivcap_val = ArxivCapDataset(
            location=args.arxivcap_dir,
            batch_size=args.batch_size,
            num_workers=args.workers,
            mode='val',
            model_name=checkpoint_path
        )
        
        imagenet_val_dataset = ImageNetValDataset(
            val_dir=args.imagenet_val_dir,
            full_imagenet_mapping_file=full_mapping_file,
            model_name=checkpoint_path
        )
        
        # Create dataloaders
        arxivcap_train_loader = DataLoader(
            arxivcap_train,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.workers,
            collate_fn=arxivcap_train.collate_fn
        )
        
        arxivcap_val_loader = arxivcap_val.train_loader
        
        imagenet_val_collate = ImageNetValCollate(imagenet_val_dataset.processor)
        imagenet_val_loader = DataLoader(
            imagenet_val_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.workers,
            collate_fn=imagenet_val_collate
        )
        
        sorted_synsets = sorted(imagenet_val_dataset.synset_to_idx.keys())
        all_class_names = [imagenet_val_dataset.idx_to_classname[idx] for idx in range(len(sorted_synsets))]
        all_class_texts = [f"a photo of a {name}" for name in all_class_names]
        
        with torch.no_grad():
            _, all_1000_text_features, _ = clip_model(None, all_class_texts)
            all_1000_text_features = all_1000_text_features.to(device)
        
        # Evaluate ArxivCap Train
        train_metrics = evaluate_arxivcap_retrieval(
            clip_model, arxivcap_train_loader, device, split_name="Train"
        )
        
        # Evaluate ArxivCap Val
        val_metrics = evaluate_arxivcap_retrieval(
            clip_model, arxivcap_val_loader, device, split_name="Val"
        )
        
        # Evaluate ImageNet Full
        print("Evaluating ImageNet Full Validation (1000 classes)")
        imagenet_full_metrics = evaluate_imagenet_accuracy(
            clip_model, imagenet_val_loader, all_1000_text_features, device
        )
        
        # Evaluate ImageNet Top 100 Degraded (filter from full results)
        print("Computing Top 100 Degraded Classes Metrics")
        
        imagenet_degraded_metrics = compute_degraded_metrics(
            imagenet_full_metrics, degraded_class_indices
        )
        
        # Remove raw predictions from full metrics before saving
        imagenet_full_metrics_clean = {
            'top1_acc': imagenet_full_metrics['top1_acc'],
            'top5_acc': imagenet_full_metrics['top5_acc'],
            'top10_acc': imagenet_full_metrics['top10_acc']
        }
        
        # Save results
        epoch_results = {
            'epoch': epoch,
            'arxivcap_train': train_metrics,
            'arxivcap_val': val_metrics,
            'imagenet_full': imagenet_full_metrics_clean,
            'imagenet_degraded': imagenet_degraded_metrics
        }
        
        all_results.append(epoch_results)
        
        # Save individual epoch results
        output_file = os.path.join(args.output_dir, f'epoch_{epoch}_results.json')
        os.makedirs(args.output_dir, exist_ok=True)
        with open(output_file, 'w') as f:
            json.dump(epoch_results, f, indent=2)

        print(f"Saved results to {output_file}")

        # Clean up
        del clip_model, arxivcap_train, arxivcap_val, imagenet_val_dataset
        torch.cuda.empty_cache()
    
    # Save combined results
    combined_file = os.path.join(args.output_dir, 'all_epochs_results.json')
    with open(combined_file, 'w') as f:
        json.dump(all_results, f, indent=2)
    
    print(f"All results saved to {combined_file}")

    
    # Create summary CSV
    summary_data = []
    for result in all_results:
        epoch = result['epoch']
        summary_data.append({
            'Epoch': epoch,
            'Train_I2T_R1': result['arxivcap_train']['i2t_r1'],
            'Train_I2T_R5': result['arxivcap_train']['i2t_r5'],
            'Train_I2T_R10': result['arxivcap_train']['i2t_r10'],
            'Train_T2I_R1': result['arxivcap_train']['t2i_r1'],
            'Train_T2I_R5': result['arxivcap_train']['t2i_r5'],
            'Train_T2I_R10': result['arxivcap_train']['t2i_r10'],
            'Val_I2T_R1': result['arxivcap_val']['i2t_r1'],
            'Val_I2T_R5': result['arxivcap_val']['i2t_r5'],
            'Val_I2T_R10': result['arxivcap_val']['i2t_r10'],
            'Val_T2I_R1': result['arxivcap_val']['t2i_r1'],
            'Val_T2I_R5': result['arxivcap_val']['t2i_r5'],
            'Val_T2I_R10': result['arxivcap_val']['t2i_r10'],
            'ImageNet_Full_Top1': result['imagenet_full']['top1_acc'],
            'ImageNet_Full_Top5': result['imagenet_full']['top5_acc'],
            'ImageNet_Full_Top10': result['imagenet_full']['top10_acc'],
            'ImageNet_Degraded_Top1': result['imagenet_degraded']['top1_acc'],
            'ImageNet_Degraded_Top5': result['imagenet_degraded']['top5_acc'],
            'ImageNet_Degraded_Top10': result['imagenet_degraded']['top10_acc'],
        })
    
    summary_df = pd.DataFrame(summary_data)
    summary_csv = os.path.join(args.output_dir, 'summary_results.csv')
    summary_df.to_csv(summary_csv, index=False)
    
    print(f"Summary CSV saved to {summary_csv}")
    print(summary_df.to_string(index=False))


if __name__ == '__main__':
    """
    Simple checkpoint evaluation script 
    Just loads checkpoints and runs evaluation functions

    Usage:
    python eval_checkpoints_simple.py \
        --checkpoint_dir ./checkpoints_arxivcap_mds_fixed \
        --arxivcap_dir ./arxivcap_splits \
        --imagenet_val_dir /path/to/imagenet/val \
        --degraded_100_file top_100_most_degraded.csv \
        --num_epochs 17
    """
    parser = argparse.ArgumentParser(description='Evaluate all checkpoints')
    
    parser.add_argument('--checkpoint_dir', type=str, required=True)
    parser.add_argument('--arxivcap_dir', type=str, required=True)
    parser.add_argument('--imagenet_val_dir', type=str, required=True)
    parser.add_argument('--degraded_100_file', type=str, required=True)
    parser.add_argument('--output_dir', type=str, default='./evaluation_results')
    parser.add_argument('--num_epochs', type=int, default=17)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--workers', type=int, default=4)
    
    args = parser.parse_args()
    
    print(f"Checkpoint directory: {args.checkpoint_dir}")
    print(f"Number of epochs: {args.num_epochs}")
    print(f"Output directory: {args.output_dir}")
    
    evaluate_all_checkpoints(args)

