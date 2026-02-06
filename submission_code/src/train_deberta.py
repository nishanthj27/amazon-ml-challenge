import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer, AutoModelForSequenceClassification,
    AdamW, get_linear_schedule_with_warmup
)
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


class TextRegressionDataset(Dataset):
    """Dataset for text regression"""
    
    def __init__(self, texts, targets=None, tokenizer=None, max_length=256):
        self.texts = texts
        self.targets = targets
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = str(self.texts[idx])
        
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        item = {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten()
        }
        
        if self.targets is not None:
            item['target'] = torch.tensor(self.targets[idx], dtype=torch.float)
        
        return item


class DeBERTaRegressor(nn.Module):
    """DeBERTa model with regression head"""
    
    def __init__(self, model_name, dropout=0.2):
        super().__init__()
        self.transformer = AutoModelForSequenceClassification.from_pretrained(
            model_name, num_labels=1, problem_type="regression"
        )
        
    def forward(self, input_ids, attention_mask):
        outputs = self.transformer(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        return outputs.logits.squeeze(-1)
    
    def get_hidden_states(self, input_ids, attention_mask):
        """Get hidden states for feature extraction"""
        outputs = self.transformer.deberta(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True
        )
        # Use mean pooling of last hidden state
        hidden_states = outputs.last_hidden_state
        attention_mask_expanded = attention_mask.unsqueeze(-1).expand(hidden_states.size()).float()
        sum_embeddings = torch.sum(hidden_states * attention_mask_expanded, 1)
        sum_mask = attention_mask_expanded.sum(1)
        embeddings = sum_embeddings / sum_mask
        return embeddings


def prepare_data():
    """Prepare data for DeBERTa training"""
    logger.info("Preparing data for DeBERTa...")
    
    # Load data
    train_df = pd.read_parquet(config['data']['processed_train'])
    test_df = pd.read_parquet(config['data']['processed_test'])
    
    # Combine text fields
    def create_text(row):
        text_parts = []
        if pd.notna(row.get('title', '')):
            text_parts.append(f"Title: {row['title']}")
        if pd.notna(row.get('bullet_points_str', '')):
            text_parts.append(f"Features: {row['bullet_points_str']}")
        if pd.notna(row.get('description', '')):
            desc = row['description'][:300]  # Limit description
            text_parts.append(f"Description: {desc}")
        if pd.notna(row.get('unit_value', '')):
            text_parts.append(f"Quantity: {row['unit_value']} {row.get('unit_type', '')}")
        return ' '.join(text_parts)
    
    train_texts = train_df.apply(create_text, axis=1).tolist()
    test_texts = test_df.apply(create_text, axis=1).tolist()
    
    return train_texts, test_texts, train_df, test_df


def train_fold(fold, train_texts, train_df, tokenizer):
    """Train DeBERTa on a single fold"""
    logger.info(f"\nTraining DeBERTa Fold {fold + 1}/{config['training']['n_folds']}")
    
    # Split data
    train_idx = train_df[train_df['fold'] != fold].index
    val_idx = train_df[train_df['fold'] == fold].index
    
    train_texts_fold = [train_texts[i] for i in train_idx]
    val_texts_fold = [train_texts[i] for i in val_idx]
    
    train_targets = train_df.loc[train_idx, 'log_price'].values
    val_targets = train_df.loc[val_idx, 'log_price'].values
    
    # Create datasets
    train_dataset = TextRegressionDataset(
        train_texts_fold, train_targets, tokenizer, 
        max_length=config['deberta']['max_length']
    )
    val_dataset = TextRegressionDataset(
        val_texts_fold, val_targets, tokenizer,
        max_length=config['deberta']['max_length']
    )
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset, 
        batch_size=config['deberta']['batch_size'],
        shuffle=True,
        num_workers=4,
        pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config['deberta']['batch_size'] * 2,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )
    
    # Initialize model
    model = DeBERTaRegressor(config['models']['deberta_name'])
    model = model.to(device)
    
    # Optimizer and scheduler
    optimizer = AdamW(
        model.parameters(),
        lr=config['deberta']['learning_rate'],
        weight_decay=config['deberta']['weight_decay']
    )
    
    total_steps = len(train_loader) * config['deberta']['epochs']
    warmup_steps = int(total_steps * config['deberta']['warmup_ratio'])
    
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps
    )
    
    # Loss function
    criterion = nn.L1Loss()
    
    # Training loop
    best_val_loss = float('inf')
    patience_counter = 0
    val_predictions = None
    
    for epoch in range(config['deberta']['epochs']):
        # Training
        model.train()
        train_loss = 0
        
        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}")
        for batch in progress_bar:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            targets = batch['target'].to(device)
            
            # Forward pass
            outputs = model(input_ids, attention_mask)
            loss = criterion(outputs, targets)
            
            # Backward pass
            loss.backward()
            
            # Gradient accumulation
            if (progress_bar.n + 1) % config['deberta']['gradient_accumulation_steps'] == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
            
            train_loss += loss.item()
            progress_bar.set_postfix({'loss': loss.item()})
        
        # Validation
        model.eval()
        val_loss = 0
        val_preds = []
        val_true = []
        
        with torch.no_grad():
            for batch in tqdm(val_loader, desc="Validation"):
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                targets = batch['target'].to(device)
                
                outputs = model(input_ids, attention_mask)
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
            model_path = os.path.join(models_dir, f'deberta_fold{fold}.pt')
            torch.save(model.state_dict(), model_path)
        else:
            patience_counter += 1
            if patience_counter >= config['deberta']['patience']:
                logger.info(f"Early stopping triggered after {epoch+1} epochs")
                break
    
    return val_predictions, val_idx


def predict_test_deberta(test_texts, tokenizer):
    """Generate test predictions using all fold models"""
    logger.info("Generating DeBERTa test predictions...")
    
    test_dataset = TextRegressionDataset(
        test_texts, None, tokenizer,
        max_length=config['deberta']['max_length']
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=config['deberta']['batch_size'] * 2,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )
    
    test_preds = np.zeros(len(test_texts))
    
    # Average predictions from all folds
    for fold in range(config['training']['n_folds']):
        # Load model
        model = DeBERTaRegressor(config['models']['deberta_name'])
        model_path = os.path.join(config['paths']['models_dir'], f'deberta_fold{fold}.pt')
        model.load_state_dict(torch.load(model_path, map_location=device))
        model = model.to(device)
        model.eval()
        
        fold_preds = []
        
        with torch.no_grad():
            for batch in tqdm(test_loader, desc=f"Fold {fold+1}"):
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                
                outputs = model(input_ids, attention_mask)
                fold_preds.extend(outputs.cpu().numpy())
        
        test_preds += np.array(fold_preds) / config['training']['n_folds']
    
    return test_preds

def main():
    try:
        # Add debug prints
        logger.info("Starting DeBERTa training...")
        
        # Set cache directory
        import os
        os.environ['TRANSFORMERS_CACHE'] = './model_cache'
        logger.info(f"Cache directory set to: {os.environ['TRANSFORMERS_CACHE']}")
        
        # Prepare data
        logger.info("Preparing data...")
        train_texts, test_texts, train_df, test_df = prepare_data()
        logger.info(f"Data loaded - Train: {len(train_texts)}, Test: {len(test_texts)}")
        
        # Load tokenizer with explicit error handling
        logger.info(f"Loading tokenizer: {config['models']['deberta_name']}")
        try:
            # Add timeout and explicit cache
            from transformers import AutoTokenizer
            
            logger.info("Importing AutoTokenizer...")
            tokenizer = AutoTokenizer.from_pretrained(
                config['models']['deberta_name'],
                cache_dir="./model_cache",
                local_files_only=False,
                trust_remote_code=False
            )
            logger.info("Tokenizer loaded successfully")
            logger.info(f"Tokenizer type: {type(tokenizer)}")
            
        except Exception as e:
            logger.error(f"Failed to load tokenizer: {str(e)}")
            import traceback
            traceback.print_exc()
            raise
        
        # Test tokenizer
        logger.info("Testing tokenizer...")
        test_output = tokenizer("test", max_length=10)
        logger.info(f"Tokenizer test successful: {test_output}")
        
        # Initialize arrays for predictions
        logger.info("Initializing prediction arrays...")
        oof_predictions = np.zeros(len(train_df))
        metrics_per_fold = []
        
        # Train on all folds
        logger.info(f"Starting cross-validation with {config['training']['n_folds']} folds...")
        for fold in range(config['training']['n_folds']):
            logger.info(f"\nStarting fold {fold + 1}/{config['training']['n_folds']}")
            try:
                val_preds, val_idx = train_fold(fold, train_texts, train_df, tokenizer)
                oof_predictions[val_idx] = val_preds
                
                # Calculate fold metrics
                val_true = train_df.loc[val_idx, 'log_price'].values
                fold_metrics = evaluate_predictions(val_true, val_preds, target_transform='log1p')
                metrics_per_fold.append(fold_metrics)
                logger.info(f"Fold {fold + 1} completed - SMAPE: {fold_metrics['smape']:.4f}")
            except Exception as e:
                logger.error(f"Error in fold {fold + 1}: {str(e)}")
                traceback.print_exc()
                raise
        
        # Rest of your code...
        
    except KeyboardInterrupt:
        logger.info("Training interrupted by user")
        raise
    except Exception as e:
        logger.error(f"Error in main: {str(e)}")
        import traceback
        traceback.print_exc()
        raise

if __name__ == "__main__":
    main()
