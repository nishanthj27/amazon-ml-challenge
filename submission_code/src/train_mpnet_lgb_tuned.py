import os
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.preprocessing import LabelEncoder, StandardScaler
import yaml
import json
from pathlib import Path

from utils import set_seed, logger
from metrics import evaluate_predictions

# Load configuration
with open('configs/config.yaml', 'r') as f:
    config = yaml.safe_load(f)

set_seed(config['training']['seed'])


def prepare_features_improved():
    """Prepare features with better preprocessing"""
    logger.info("Preparing improved features for MPNet + LightGBM...")
    
    # Load data
    train_df = pd.read_parquet(config['data']['processed_train'])
    test_df = pd.read_parquet(config['data']['processed_test'])
    
    # Load embeddings
    embeddings_dir = config['paths']['embeddings_dir']
    
    # Try PCA versions first
    try:
        train_mpnet = np.load(os.path.join(embeddings_dir, 'train_mpnet_pca.npy'))
        test_mpnet = np.load(os.path.join(embeddings_dir, 'test_mpnet_pca.npy'))
    except:
        train_mpnet = np.load(os.path.join(embeddings_dir, 'train_mpnet_768.npy'))
        test_mpnet = np.load(os.path.join(embeddings_dir, 'test_mpnet_768.npy'))
    
    try:
        train_clip = np.load(os.path.join(embeddings_dir, 'train_clip_pca.npy'))
        test_clip = np.load(os.path.join(embeddings_dir, 'test_clip_pca.npy'))
    except:
        train_clip = np.load(os.path.join(embeddings_dir, 'train_clip_512.npy'))
        test_clip = np.load(os.path.join(embeddings_dir, 'test_clip_512.npy'))
    
    try:
        train_effnet = np.load(os.path.join(embeddings_dir, 'train_effnet_pca.npy'))
        test_effnet = np.load(os.path.join(embeddings_dir, 'test_effnet_pca.npy'))
    except:
        train_effnet = np.load(os.path.join(embeddings_dir, 'train_effnet_1792.npy'))
        test_effnet = np.load(os.path.join(embeddings_dir, 'test_effnet_1792.npy'))
    
    # Load structured features
    features_dir = config['paths']['features_dir']
    train_struct = pd.read_parquet(os.path.join(features_dir, 'train_structured.parquet'))
    test_struct = pd.read_parquet(os.path.join(features_dir, 'test_structured.parquet'))
    
    # Better encoding for categorical features
    categorical_cols = ['unit_type', 'brand']
    
    # Use target encoding for brand
    brand_means = train_df.groupby('brand')['log_price'].agg(['mean', 'count']).reset_index()
    brand_means = brand_means[brand_means['count'] >= 5]  # Only brands with 5+ products
    brand_encoding = dict(zip(brand_means['brand'], brand_means['mean']))
    global_mean = train_df['log_price'].mean()
    
    train_struct['brand_encoded'] = train_struct['brand'].map(brand_encoding).fillna(global_mean)
    test_struct['brand_encoded'] = test_struct['brand'].map(brand_encoding).fillna(global_mean)
    
    # Simple encoding for unit_type
    unit_encoding = {
        'ounce': 0, 'oz': 0, 'fl oz': 1, 'count': 2, 'pound': 3, 
        'gram': 4, 'kilogram': 5, 'liter': 6, 'ml': 7, 'unknown': 8
    }
    train_struct['unit_type_encoded'] = train_struct['unit_type'].str.lower().map(unit_encoding).fillna(8)
    test_struct['unit_type_encoded'] = test_struct['unit_type'].str.lower().map(unit_encoding).fillna(8)
    
    # Create interaction features
    train_struct['value_per_count'] = train_struct['unit_value'] / train_struct['pack_count'].clip(lower=1)
    test_struct['value_per_count'] = test_struct['unit_value'] / test_struct['pack_count'].clip(lower=1)
    
    train_struct['is_multipack'] = (train_struct['pack_count'] > 1).astype(int)
    test_struct['is_multipack'] = (test_struct['pack_count'] > 1).astype(int)
    
    # Log transform skewed features
    train_struct['log_unit_value'] = np.log1p(train_struct['unit_value'].fillna(1))
    test_struct['log_unit_value'] = np.log1p(test_struct['unit_value'].fillna(1))
    
    train_struct['log_text_length'] = np.log1p(train_struct['text_length'])
    test_struct['log_text_length'] = np.log1p(test_struct['text_length'])
    
    # Select features
    struct_features = [
        'pack_count', 'log_unit_value', 'log_text_length', 'value_per_count',
        'is_organic', 'is_gourmet', 'is_premium', 'is_pack', 'is_gift', 'is_multipack',
        'unit_type_encoded', 'brand_encoded'
    ]
    
    # Fill missing values
    train_struct = train_struct.fillna(0)
    test_struct = test_struct.fillna(0)
    
    # Scale structured features
    scaler = StandardScaler()
    train_struct_scaled = scaler.fit_transform(train_struct[struct_features])
    test_struct_scaled = scaler.transform(test_struct[struct_features])
    
    # Combine all features
    train_features = np.hstack([
        train_mpnet,
        train_clip,
        train_effnet,
        train_struct_scaled
    ])
    
    test_features = np.hstack([
        test_mpnet,
        test_clip,
        test_effnet,
        test_struct_scaled
    ])
    
    logger.info(f"Feature shapes - Train: {train_features.shape}, Test: {test_features.shape}")
    
    return train_features, test_features, train_df, test_df


def train_lgb_cv_improved(train_features, train_df):
    """Train LightGBM with better hyperparameters"""
    logger.info("Training improved MPNet + LightGBM...")
    
    y_train = train_df['log_price'].values
    
    # Better parameters for this problem
    lgb_params = {
        'objective': 'regression',
        'metric': 'mae',
        'num_leaves': 127,
        'max_depth': -1,
        'learning_rate': 0.02,
        'feature_fraction': 0.7,
        'bagging_fraction': 0.7,
        'bagging_freq': 1,
        'min_child_samples': 10,
        'lambda_l1': 0.1,
        'lambda_l2': 0.1,
        'seed': config['training']['seed'],
        'n_jobs': -1,
        'verbose': -1
    }
    
    oof_predictions = np.zeros(len(train_df))
    models = []
    metrics_per_fold = []
    
    for fold in range(config['training']['n_folds']):
        logger.info(f"\nTraining Fold {fold + 1}/{config['training']['n_folds']}")
        
        train_idx = train_df[train_df['fold'] != fold].index
        val_idx = train_df[train_df['fold'] == fold].index
        
        X_train, X_val = train_features[train_idx], train_features[val_idx]
        y_train_fold, y_val_fold = y_train[train_idx], y_train[val_idx]
        
        train_set = lgb.Dataset(X_train, y_train_fold)
        val_set = lgb.Dataset(X_val, y_val_fold, reference=train_set)
        
        model = lgb.train(
            lgb_params,
            train_set,
            num_boost_round=3000,
            valid_sets=[train_set, val_set],
            valid_names=['train', 'val'],
            callbacks=[
                lgb.early_stopping(300),
                lgb.log_evaluation(200)
            ]
        )
        
        val_pred = model.predict(X_val, num_iteration=model.best_iteration)
        oof_predictions[val_idx] = val_pred
        
        fold_metrics = evaluate_predictions(y_val_fold, val_pred, target_transform='log1p')
        metrics_per_fold.append(fold_metrics)
        logger.info(f"Fold {fold + 1} - SMAPE: {fold_metrics['smape']:.4f}")
        
        models_dir = config['paths']['models_dir']
        os.makedirs(models_dir, exist_ok=True)
        model_path = os.path.join(models_dir, f'mpnet_lgb_improved_fold{fold}.txt')
        model.save_model(model_path)
        models.append(model)
    
    overall_metrics = evaluate_predictions(y_train, oof_predictions, target_transform='log1p')
    logger.info(f"\nOverall CV - SMAPE: {overall_metrics['smape']:.4f}")
    
    oof_dir = config['paths']['oof_dir']
    os.makedirs(oof_dir, exist_ok=True)
    np.save(os.path.join(oof_dir, 'mpnet_lgb_improved_oof.npy'), oof_predictions)
    
    return models, oof_predictions


def main():
    train_features, test_features, train_df, test_df = prepare_features_improved()
    models, oof_predictions = train_lgb_cv_improved(train_features, train_df)
    
    # Generate test predictions
    test_preds = np.zeros(len(test_features))
    for model in models:
        test_preds += model.predict(test_features, num_iteration=model.best_iteration) / len(models)
    
    # Save predictions
    test_df['price'] = np.expm1(test_preds)
    test_df['price'] = test_df['price'].clip(lower=0.01)
    
    submission_dir = config['paths']['submission_dir']
    os.makedirs(submission_dir, exist_ok=True)
    test_df[['sample_id', 'price']].to_csv(
        os.path.join(submission_dir, 'mpnet_lgb_improved.csv'), 
        index=False
    )
    
    logger.info("Improved baseline complete!")


if __name__ == "__main__":
    main()
