import torch
from torch.utils.data import Dataset, DataLoader, Sampler
from transformers import CLIPProcessor
from PIL import Image
import json
import numpy as np
from pathlib import Path    

class ArxivCapDataset(Dataset):
    """ArxivCap dataset for image-text retrieval"""
    
    def __init__(self, location='./arxivcap_splits', 
                 batch_size=64, num_workers=0, mode='train',
                 model_name='openai/clip-vit-base-patch32', **kwargs):
        self.data_root = Path(location)
        self.mode = mode
        
        # Load CLIP processor once
        self.processor = CLIPProcessor.from_pretrained(model_name)
        
        # Load data
        json_file = self.data_root / f'{mode}.json'
        with open(json_file, 'r') as f:
            self.data = json.load(f)
        
        print(f"Loaded ArxivCap {mode}: {len(self.data)} samples")
        
        # Create dataloader
        self.train_loader = DataLoader(
            self,
            batch_size=batch_size,
            shuffle=(mode == 'train'),
            num_workers=num_workers,
            collate_fn=self.collate_fn
        )
        
        self.template = None
        self.classnames = []
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        item = self.data[idx]
        img_path = self.data_root / item['image_path']
        
        image = Image.open(img_path).convert('RGB')
        caption = item['caption']
        
        return (image, caption, idx, idx, 1)
    
    def collate_fn(self, batch):
        """Process batch with CLIP processor"""
        images = [item[0] for item in batch]
        captions = [item[1] for item in batch]
        image_ids = torch.tensor([item[2] for item in batch])
        text_ids = torch.tensor([item[3] for item in batch])
        labels = torch.tensor([item[4] for item in batch])
        
        image_inputs = self.processor(images=images, return_tensors='pt', padding=True)
        pixel_values = image_inputs['pixel_values']
        
        return pixel_values, captions, image_ids, text_ids, labels


class ImageNetConstraint(Dataset):
    """ImageNet constraint dataset with custom sampling"""
    
    def __init__(self, control_size=1000, location='./imagenet_train',
                 batch_size=64, samples_per_class=3,
                 num_workers=0, mode='train',
                 degraded_100_file='top_100_most_degraded.csv',
                 model_name='openai/clip-vit-base-patch32',
                 num_iterations=None,
                 target_dataset_size=None, 
                 target_batch_size=None,    
                 **kwargs):
        self.location = Path(location)
        self.control_size = control_size
        self.samples_per_class = samples_per_class
        
        # Load CLIP processor
        self.processor = CLIPProcessor.from_pretrained(model_name)
        
        # Load top 100 degraded classes
        import pandas as pd
        degraded_df = pd.read_csv(degraded_100_file)
        
        self.classnames = degraded_df['Class_Name'].tolist()
        self.synsets = degraded_df['Synset'].tolist()
        self.num_classes = len(self.classnames)

        print(f"Target: Top {self.num_classes} most degraded classes")
       
        self.template = None
        
        # Load samples
        self.samples = []
        samples_per_class_count = []
        
        for local_idx, (class_name, synset) in enumerate(zip(self.classnames, self.synsets)):
            class_dir = self.location / synset
            if not class_dir.exists():
                print(f"Warning: {class_dir} not found")
                continue
            
            image_paths = list(class_dir.glob('*.JPEG'))[:control_size]
            samples_per_class_count.append(len(image_paths))
            
            for img_path in image_paths:
                self.samples.append({
                    'path': str(img_path),
                    'local_idx': local_idx,
                    'synset': synset,
                    'class_name': class_name
                })

        print(f"Total samples: {len(self.samples)}")
        print(f"Samples per class: min={min(samples_per_class_count)}, "
              f"max={max(samples_per_class_count)}, avg={np.mean(samples_per_class_count):.1f}")
        
        # Auto calculate num_iterations to match target dataset
        if num_iterations is None and target_dataset_size is not None and target_batch_size is not None:
            num_iterations = int(np.ceil(target_dataset_size / target_batch_size))

        
        stratified_sampler = StratifiedConstraintSampler(
            self, 
            samples_per_class=samples_per_class,
            num_iterations=num_iterations
        )
        
        # Create dataloader with stratified sampler
        # batch_size must be num_classes * samples_per_class
        effective_batch_size = self.num_classes * samples_per_class
        
        self.train_loader = DataLoader(
            self,
            batch_size=effective_batch_size,
            sampler=stratified_sampler,  
            num_workers=num_workers,
            collate_fn=self.collate_fn,
            drop_last=False  
        )
        
        print(f"Constraint DataLoader Configuration:")
        print(f"Effective batch size: {effective_batch_size} ({self.num_classes} classes × {samples_per_class} samples)")
        print(f"Batches per epoch: {len(stratified_sampler) // effective_batch_size}")
        
        # For evaluation
        self.train_dataset_eval = self
        self.test_loader = DataLoader(
            self,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            collate_fn=self.collate_fn
        )
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        sample = self.samples[idx]
        image = Image.open(sample['path']).convert('RGB')
        return image, sample['local_idx'], sample['synset'], idx
    
    def collate_fn(self, batch):
        """Process batch with CLIP processor"""
        images = [item[0] for item in batch]
        local_indices = torch.tensor([item[1] for item in batch])
        synsets = [item[2] for item in batch]
        sample_indices = torch.tensor([item[3] for item in batch])
        
        image_inputs = self.processor(images=images, return_tensors='pt', padding=True)
        pixel_values = image_inputs['pixel_values']
        
        return pixel_values, local_indices, synsets, sample_indices


class ImageNetValDataset(Dataset):
    """ImageNet validation dataset for all 1000 classes"""
    
    def __init__(self, val_dir, full_imagenet_mapping_file,
                 model_name='openai/clip-vit-base-patch32'):
        self.val_dir = Path(val_dir)
        self.processor = CLIPProcessor.from_pretrained(model_name)
        
        # Load full ImageNet mapping
        with open(full_imagenet_mapping_file) as f:
            full_mapping = json.load(f)
        
        # Create synset to index mapping (sorted order matches CLIP)
        sorted_synsets = sorted(full_mapping.keys())
        self.synset_to_idx = {synset: idx for idx, synset in enumerate(sorted_synsets)}
        self.idx_to_classname = {idx: full_mapping[synset] for idx, synset in enumerate(sorted_synsets)}
        
        # Load validation samples
        self.samples = []
        
        # Standard ImageNet validation format: val/n01440764/*.JPEG
        for synset in sorted_synsets:
            synset_dir = self.val_dir / synset
            if synset_dir.exists():
                for img_path in synset_dir.glob('*.JPEG'):
                    self.samples.append({
                        'path': str(img_path),
                        'label': self.synset_to_idx[synset],
                        'class_name': self.idx_to_classname[self.synset_to_idx[synset]]
                    })
        
        print(f"Loaded ImageNet validation: {len(self.samples)} samples")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        sample = self.samples[idx]
        image = Image.open(sample['path']).convert('RGB')
        return image, sample['label'], sample['class_name']



class StratifiedConstraintSampler(Sampler):
    """
    Ensures every class is represented in every batch.
    For 100 classes with samples_per_class=3:
    - Each batch will have exactly 300 samples
    - Each class will have exactly 3 random samples in every batch
    - Can cycle through data multiple times if num_iterations requires it
    """
    def __init__(self, dataset, samples_per_class=3, num_iterations=None):
        self.dataset = dataset
        self.samples_per_class = samples_per_class
        self.num_classes = dataset.num_classes
        
        # Group indices by class
        self.class_indices = [[] for _ in range(self.num_classes)]
        for idx, sample in enumerate(dataset.samples):
            class_idx = sample['local_idx']
            self.class_indices[class_idx].append(idx)
        
        # Find minimum samples per class
        min_samples = min(len(indices) for indices in self.class_indices)
        
        # Calculate iterations
        if num_iterations is None:
            self.num_iterations = min_samples // samples_per_class
        else:
            self.num_iterations = num_iterations
        
        total_samples_needed = self.num_iterations * samples_per_class
        

        print(f"StratifiedConstraintSampler Configuration:")
        print(f"Number of classes: {self.num_classes}")
        print(f"Samples per class per batch: {samples_per_class}")
        print(f"Total samples per batch: {self.num_classes * samples_per_class}")
        print(f"Number of iterations: {self.num_iterations}")
        print(f"Minimum samples per class: {min_samples}")
        print(f"Total samples needed per class: {total_samples_needed}")
        
        if total_samples_needed > min_samples:
            cycles = total_samples_needed / min_samples
            print(f"Will cycle through data {cycles:.2f}")
        else:
            usage = 100 * total_samples_needed / min_samples
            print(f"Uses {usage:.1f}% of available data per epoch")
    
    def __iter__(self):
        # Create a pool for each class that can be cycled
        class_pools = []
        for class_idx in range(self.num_classes):
            indices = self.class_indices[class_idx].copy()
            np.random.shuffle(indices)
            class_pools.append(indices)
        
        # Track position in each pool
        pool_positions = [0] * self.num_classes
        
        for iteration in range(self.num_iterations):
            batch_indices = []
            
            # Sample exactly samples_per_class from each class
            for class_idx in range(self.num_classes):
                pool = class_pools[class_idx]
                pos = pool_positions[class_idx]
                
                # Collect samples
                selected = []
                for _ in range(self.samples_per_class):
                    selected.append(pool[pos])
                    pos += 1
                    
                    # Cycle if we reach the end
                    if pos >= len(pool):
                        np.random.shuffle(pool)
                        pos = 0
                
                pool_positions[class_idx] = pos
                batch_indices.extend(selected)
            
            # Shuffle within batch to mix classes
            np.random.shuffle(batch_indices)
            
            for idx in batch_indices:
                yield idx
    
    def __len__(self):
        return self.num_iterations * self.num_classes * self.samples_per_class


class ImageNetValCollate:
    """Collate function for ImageNet validation dataloader"""
    def __init__(self, processor):
        self.processor = processor
    
    def __call__(self, batch):
        images = [item[0] for item in batch]
        labels = [item[1] for item in batch]
        class_names = [item[2] for item in batch]
        
        pixel_values = self.processor(
            images=images,
            return_tensors='pt',
            padding=True
        )['pixel_values']
        
        return pixel_values, torch.tensor(labels), class_names
    