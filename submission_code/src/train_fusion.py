import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
import yaml
import json
from pathlib import Path
from tqdm import tqdm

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


class FusionDataset(Dataset):
    """Dataset for multimodal fusion"""
    
    def __init__(self, features, targets=None):
        self.features = torch.FloatTensor(features)
        self.targets = torch.FloatTensor(targets) if targets is not None else None
    
    def __len__(self):
        return len(self.features)
    
    def __getitem__(self, idx):
        if self.targets is not None:
            return self.features[idx], self.targets[idx]
        return self.features[idx]


class FusionMLP(nn.Module):
    """Multimodal fusion MLP"""
    
    def __init__(self, input_dim, hidden_dims=[512, 128], dropout_rates=[0.2, 0.1]):
        super().__init__()
        
        layers = []
        prev_dim = input_dim
        
        for i, (hidden_dim, dropout) in enumerate(zip(hidden_dims, dropout_rates)):
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout)
            ])
            prev_dim = hidden_dim
        
        # Final layer
        layers.append(nn.Linear(prev_dim, 1))
        self.model = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.model(x).squeeze(-1)


def prepare_fusion_features():
    """Prepare concatenated features for fusion"""
    logger.info("Preparing features for multimodal fusion...")
    
    # Load data
    train_df = pd.read_parquet(config['data']['processed_train'])
    test_df = pd.read_parquet(config['data']['processed_test'])
    
    # Load embeddings
    embeddings_dir = config['paths']['embeddings_dir']
    
    # Use PCA-reduced embeddings if available, otherwise original
    embeddings_to_load = [
        ('mpnet', 'train_mpnet_pca.npy', 'train_mpnet_768.npy'),
        ('clip', 'train_clip_pca.npy', 'train_clip_512.npy'),
        ('effnet', 'train_effnet_pca.npy', 'train_effnet_1792.npy')
    ]
    
    train_embeddings = []
    test_embeddings = []
    
    for name, pca_file, orig_file in embeddings_to_load:
        # Try PCA version first
        train_path = os.path.join(embeddings_dir, pca_file)
        if not os.path.exists(train_path):
            train_path = os.path.join(embeddings_dir, orig_file)
        
        test_path = train_path.replace('train_', 'test_')
        
        train_emb = np.load(train_path)
        test_emb = np.load(test_path)
        
        train_embeddings.append(train_emb)
        test_embeddings.append(test_emb)
        
        logger.info(f"Loaded {name} embeddings: {train_emb.shape}")
    
    # Load structured features
    features_dir = config['paths']['features_dir']
    train_struct = pd.read_parquet(os.path.join(features_dir, 'train_structured.parquet'))
    test_struct = pd.read_parquet(os.path.join(features_dir, 'test_structured.parquet'))
    
    # Prepare structured features
    from sklearn.preprocessing import LabelEncoder
    
    categorical_cols = ['unit_type', 'brand']
    label_encoders = {}
    
    for col in categorical_cols:
        le = LabelEncoder()
        train_struct[f'{col}_encoded'] = le.fit_transform(train_struct[col].fillna('unknown'))
        test_struct[f'{col}_encoded'] = le.transform(test_struct[col].fillna('unknown').apply(
            lambda x: x if x in le.classes_ else 'unknown'
        ))
        label_encoders[col] = le
    
    struct_features = [
        'pack_count', 'unit_value', 'text_length',
        'is_organic', 'is_gourmet', 'is_premium', 'is_pack', 'is_gift',
        'unit_type_encoded', 'brand_encoded'
    ]
    
    train_struct['unit_value'] = train_struct['unit_value'].fillna(1.0)
    test_struct['unit_value'] = test_struct['unit_value'].fillna(1.0)
    
    # Normalize structured features
    scaler = StandardScaler()
    train_struct_scaled = scaler.fit_transform(train_struct[struct_features])
    test_struct_scaled = scaler.transform(test_struct[struct_features])
    
    # Concatenate all features
    train_features = np.hstack(train_embeddings + [train_struct_scaled])
    test_features = np.hstack(test_embeddings + [test_struct_scaled])
    
    logger.info(f"Final feature dimensions - Train: {train_features.shape}, Test: {test_features.shape}")
    
    # Save scaler for later use
    import joblib
    joblib.dump(scaler, os.path.join(config['paths']['models_dir'], 'fusion_scaler.pkl'))
    
    return train_features, test_features, train_df, test_df


def train_fold(fold, train_features, train_df):
    """Train fusion model on a single fold"""
    logger.info(f"\nTraining Fusion MLP Fold {fold + 1}/{config['training']['n_folds']}")
    
    # Split data
    train_idx = train_df[train_df['fold'] != fold].index.values
    val_idx = train_df[train_df['fold'] == fold].index.values
    
    X_train, X_val = train_features[train_idx], train_features[val_idx]
    y_train = train_df.loc[train_idx, 'log_price'].values
    y_val = train_df.loc[val_idx, 'log_price'].values
    
    # Create datasets
    train_dataset = FusionDataset(X_train, y_train)
    val_dataset = FusionDataset(X_val, y_val)
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['fusion']['batch_size'],
        shuffle=True,
        num_workers=4,
        pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config['fusion']['batch_size'] * 2,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )
    
    # Initialize model
    input_dim = train_features.shape[1]
    model = FusionMLP(
        input_dim=input_dim,
        hidden_dims=config['fusion']['hidden_dims'],
        dropout_rates=config['fusion']['dropout_rates']
    )
    model = model.to(device)
    
    # Optimizer and scheduler
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config['fusion']['learning_rate'],
        weight_decay=1e-5
    )
    
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=2, verbose=True
    )
    
    # Loss function
    criterion = nn.L1Loss()
    
    # Training loop
    best_val_loss = float('inf')
    patience_counter = 0
    val_predictions = None
    
    for epoch in range(config['fusion']['epochs']):
        # Training
        model.train()
        train_loss = 0
        
        for features, targets in tqdm(train_loader, desc=f"Epoch {epoch+1}"):
            features = features.to(device)
            targets = targets.to(device)
            
            optimizer.zero_grad()
            outputs = model(features)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
        
        # Validation
        model.eval()
        val_loss = 0
        val_preds = []
        val_true = []
        
        with torch.no_grad():
            for features, targets in val_loader:
                features = features.to(device)
                targets = targets.to(device)
                
                outputs = model(features)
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
        
        scheduler.step(avg_val_loss)
        
        # Early stopping
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            val_predictions = val_preds
            patience_counter = 0
            
            # Save model
            models_dir = config['paths']['models_dir']
            os.makedirs(models_dir, exist_ok=True)
            model_path = os.path.join(models_dir, f'fusion_fold{fold}.pt')
            torch.save(model.state_dict(), model_path)
        else:
            patience_counter += 1
            if patience_counter >= config['fusion']['patience']:
                logger.info(f"Early stopping triggered after {epoch+1} epochs")
                break
    
    return val_predictions, val_idx


def predict_test_fusion(test_features):
    """Generate test predictions using all fold models"""
    logger.info("Generating Fusion test predictions...")
    
    test_dataset = FusionDataset(test_features, None)
    test_loader = DataLoader(
        test_dataset,
        batch_size=config['fusion']['batch_size'] * 2,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )
    
    test_preds = np.zeros(len(test_features))
    input_dim = test_features.shape[1]
    
    # Average predictions from all folds
    for fold in range(config['training']['n_folds']):
        # Load model
        model = FusionMLP(
            input_dim=input_dim,
            hidden_dims=config['fusion']['hidden_dims'],
            dropout_rates=config['fusion']['dropout_rates']
        )
        model_path = os.path.join(config['paths']['models_dir'], f'fusion_fold{fold}.pt')
        model.load_state_dict(torch.load(model_path, map_location=device))
        model = model.to(device)
        model.eval()
        
        fold_preds = []
        
        with torch.no_grad():
            for features in tqdm(test_loader, desc=f"Fold {fold+1}"):
                features = features.to(device)
                outputs = model(features)
                fold_preds.extend(outputs.cpu().numpy())
        
        test_preds += np.array(fold_preds) / config['training']['n_folds']
    
    return test_preds


def main():
    # Prepare features
    train_features, test_features, train_df, test_df = prepare_fusion_features()
    
    # Train on all folds
    oof_predictions = np.zeros(len(train_df))
    metrics_per_fold = []
    
    for fold in range(config['training']['n_folds']):
        val_preds, val_idx = train_fold(fold, train_features, train_df)
        oof_predictions[val_idx] = val_preds
        
        # Calculate fold metrics
        val_true = train_df.loc[val_idx, 'log_price'].values
        fold_metrics = evaluate_predictions(val_true, val_preds, target_transform='log1p')
        metrics_per_fold.append(fold_metrics)
    
    # Overall metrics
    overall_metrics = evaluate_predictions(
        train_df['log_price'].values, oof_predictions, target_transform='log1p'
    )
    logger.info(f"\nOverall Fusion CV - SMAPE: {overall_metrics['smape']:.4f}")
    
    # Save OOF predictions
    oof_dir = config['paths']['oof_dir']
    os.makedirs(oof_dir, exist_ok=True)
    np.save(os.path.join(oof_dir, 'fusion_oof.npy'), oof_predictions)
    
    # Save metrics
    metrics_summary = {
        'overall': overall_metrics,
        'per_fold': metrics_per_fold,
        'mean_smape': np.mean([m['smape'] for m in metrics_per_fold]),
        'std_smape': np.std([m['smape'] for m in metrics_per_fold])
    }
    
    with open(os.path.join(oof_dir, 'fusion_metrics.json'), 'w') as f:
        json.dump(metrics_summary, f, indent=2)
    
    # Generate test predictions
    test_predictions = predict_test_fusion(test_features)
    np.save(os.path.join(oof_dir, 'fusion_test_log.npy'), test_predictions)
    
    logger.info("Fusion training complete!")


if __name__ == "__main__":
    main()

