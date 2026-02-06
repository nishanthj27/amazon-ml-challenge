import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.cuda.amp import GradScaler, autocast
import timm
from PIL import Image
import torchvision.transforms as transforms
from tqdm import tqdm
import yaml
import json
from pathlib import Path

from utils import set_seed, logger
from metrics import evaluate_predictions

# Load configuration
with open('configs/config.yaml', 'r') as f:
    config = yaml.safe_load(f)

# Set device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
logger.info(f"Using device: {device}")

# Set seed
set_seed(config['training']['seed'])


class ImageRegressionDataset(Dataset):
    """Dataset for image regression"""
    
    def __init__(self, image_paths, targets=None, transform=None):
        self.image_paths = image_paths
        self.targets = targets
        self.transform = transform
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        image_path = self.image_paths[idx]
        
        # Handle missing images
        if pd.isna(image_path) or not os.path.exists(image_path):
            # Return random noise image
            image = Image.new('RGB', (224, 224), color='white')
        else:
            try:
                image = Image.open(image_path).convert('RGB')
            except Exception as e:
                logger.warning(f"Error loading image {image_path}: {e}")
                image = Image.new('RGB', (224, 224), color='white')
        
        if self.transform:
            image = self.transform(image)
        
        if self.targets is not None:
            return image, torch.tensor(self.targets[idx], dtype=torch.float)
        return image


class EfficientNetRegressor(nn.Module):
    """EfficientNet with regression head"""
    
    def __init__(self, model_name='tf_efficientnet_b4_ns', pretrained=True):
        super().__init__()
        self.backbone = timm.create_model(model_name, pretrained=pretrained, num_classes=0)
        self.feature_dim = self.backbone.num_features
        
        # Regression head
        self.head = nn.Sequential(
            nn.Linear(self.feature_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 1)
        )
    
    def forward(self, x):
        features = self.backbone(x)
        output = self.head(features)
        return output.squeeze(-1)
    
    def get_features(self, x):
        """Extract features for fusion"""
        with torch.no_grad():
            features = self.backbone(x)
        return features


def get_transforms(is_train=True):
    """Get image transforms"""
    if is_train:
        return transforms.Compose([
            transforms.RandomResizedCrop(config['efficientnet']['image_size'], scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
            transforms.RandomRotation(degrees=5),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    else:
        return transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(config['efficientnet']['image_size']),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])


def train_fold(fold, train_df):
    """Train EfficientNet on a single fold"""
    logger.info(f"\nTraining EfficientNet Fold {fold + 1}/{config['training']['n_folds']}")
    
    # Split data
    train_idx = train_df[train_df['fold'] != fold].index
    val_idx = train_df[train_df['fold'] == fold].index
    
    train_paths = train_df.loc[train_idx, 'image_path'].tolist()
    val_paths = train_df.loc[val_idx, 'image_path'].tolist()
    
    train_targets = train_df.loc[train_idx, 'log_price'].values
    val_targets = train_df.loc[val_idx, 'log_price'].values
    
    # Create datasets
    train_dataset = ImageRegressionDataset(
        train_paths, train_targets, 
        transform=get_transforms(is_train=True)
    )
    val_dataset = ImageRegressionDataset(
        val_paths, val_targets,
        transform=get_transforms(is_train=False)
    )
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['efficientnet']['batch_size'],
        shuffle=True,
        num_workers=4,
        pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config['efficientnet']['batch_size'] * 2,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )
    
    # Initialize model
    model = EfficientNetRegressor(config['models']['efficientnet_name'])
    model = model.to(device)
    
    # Optimizer with different learning rates
    backbone_params = model.backbone.parameters()
    head_params = model.head.parameters()
    
    optimizer = torch.optim.AdamW([
        {'params': backbone_params, 'lr': config['efficientnet']['lr_backbone']},
        {'params': head_params, 'lr': config['efficientnet']['lr_head']}
    ], weight_decay=config['efficientnet']['weight_decay'])
    
    # Learning rate scheduler
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config['efficientnet']['epochs']
    )
    
    # Loss function
    criterion = nn.L1Loss()
    
    # Mixed precision training
    scaler = GradScaler() if config['training']['mixed_precision'] else None
    
    # Training loop
    best_val_loss = float('inf')
    patience_counter = 0
    val_predictions = None
    
    for epoch in range(config['efficientnet']['epochs']):
        # Training
        model.train()
        train_loss = 0
        
        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}")
        for images, targets in progress_bar:
            images = images.to(device)
            targets = targets.to(device)
            
            optimizer.zero_grad()
            
            if config['training']['mixed_precision']:
                with autocast():
                    outputs = model(images)
                    loss = criterion(outputs, targets)
                
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                outputs = model(images)
                loss = criterion(outputs, targets)
                loss.backward()
                optimizer.step()
            
            train_loss += loss.item()
            progress_bar.set_postfix({'loss': loss.item()})
        
        scheduler.step()
        
        # Validation
        model.eval()
        val_loss = 0
        val_preds = []
        val_true = []
        
        with torch.no_grad():
            for images, targets in tqdm(val_loader, desc="Validation"):
                images = images.to(device)
                targets = targets.to(device)
                
                outputs = model(images)
                loss = criterion(outputs, targets)
                
                val_loss += loss.item()
                val_preds.extend(outputs.cpu().numpy())
                val_true.extend(targets.cpu().numpy())
        
        # Calculate metrics
        val_preds = np.array(val_preds)
        val_true = np.array(val_true)
        val_metrics = evaluate_predictions(val_true, val_preds, target_transform='log1p')
        
        avg_train_loss = train_loss / len(train_loader)
        avg_val_loss = val_loss / len(val_loader)
        
        logger.info(f"Epoch {epoch+1} - Train Loss: {avg_train_loss:.4f}, "
                   f"Val Loss: {avg_val_loss:.4f}, Val SMAPE: {val_metrics['smape']:.4f}")
        
        # Early stopping
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            val_predictions = val_preds
            patience_counter = 0
            
            # Save model
            models_dir = config['paths']['models_dir']
            os.makedirs(models_dir, exist_ok=True)
            model_path = os.path.join(models_dir, f'effnet_fold{fold}.pt')
            torch.save(model.state_dict(), model_path)
        else:
            patience_counter += 1
            if patience_counter >= config['efficientnet']['patience']:
                logger.info(f"Early stopping triggered after {epoch+1} epochs")
                break
    
    return val_predictions, val_idx


def predict_test_effnet(test_df):
    """Generate test predictions using all fold models"""
    logger.info("Generating EfficientNet test predictions...")
    
    test_paths = test_df['image_path'].tolist()
    test_dataset = ImageRegressionDataset(
        test_paths, None,
        transform=get_transforms(is_train=False)
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=config['efficientnet']['batch_size'] * 2,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )
    
    test_preds = np.zeros(len(test_df))
    
    # Average predictions from all folds
    for fold in range(config['training']['n_folds']):
        # Load model
        model = EfficientNetRegressor(config['models']['efficientnet_name'])
        model_path = os.path.join(config['paths']['models_dir'], f'effnet_fold{fold}.pt')
        model.load_state_dict(torch.load(model_path, map_location=device))
        model = model.to(device)
        model.eval()
        
        fold_preds = []
        
        with torch.no_grad():
            for images in tqdm(test_loader, desc=f"Fold {fold+1}"):
                images = images.to(device)
                outputs = model(images)
                fold_preds.extend(outputs.cpu().numpy())
        
        test_preds += np.array(fold_preds) / config['training']['n_folds']
    
    return test_preds


def main():
    # Load data
    train_df = pd.read_parquet(config['data']['processed_train'])
    test_df = pd.read_parquet(config['data']['processed_test'])
    
    # Train on all folds
    oof_predictions = np.zeros(len(train_df))
    metrics_per_fold = []
    
    for fold in range(config['training']['n_folds']):
        val_preds, val_idx = train_fold(fold, train_df)
        oof_predictions[val_idx] = val_preds
        
        # Calculate fold metrics
        val_true = train_df.loc[val_idx, 'log_price'].values
        fold_metrics = evaluate_predictions(val_true, val_preds, target_transform='log1p')
        metrics_per_fold.append(fold_metrics)
    
    # Overall metrics
    overall_metrics = evaluate_predictions(
        train_df['log_price'].values, oof_predictions, target_transform='log1p'
    )
    logger.info(f"\nOverall EfficientNet CV - SMAPE: {overall_metrics['smape']:.4f}")
    
    # Save OOF predictions
    oof_dir = config['paths']['oof_dir']
    os.makedirs(oof_dir, exist_ok=True)
    np.save(os.path.join(oof_dir, 'effnet_oof.npy'), oof_predictions)
    
    # Save metrics
    metrics_summary = {
        'overall': overall_metrics,
        'per_fold': metrics_per_fold,
        'mean_smape': np.mean([m['smape'] for m in metrics_per_fold]),
        'std_smape': np.std([m['smape'] for m in metrics_per_fold])
    }
    
    with open(os.path.join(oof_dir, 'effnet_metrics.json'), 'w') as f:
        json.dump(metrics_summary, f, indent=2)
    
    # Generate test predictions
    test_predictions = predict_test_effnet(test_df)
    np.save(os.path.join(oof_dir, 'effnet_test_log.npy'), test_predictions)
    
    logger.info("EfficientNet training complete!")


if __name__ == "__main__":
    main()
