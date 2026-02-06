import os
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.preprocessing import LabelEncoder
import yaml
import json
from pathlib import Path

from utils import set_seed, logger
from metrics import evaluate_predictions

# Load configuration
with open('configs/config.yaml', 'r') as f:
    config = yaml.safe_load(f)

# Set seed
set_seed(config['training']['seed'])


def prepare_features():
    """Prepare features for LightGBM training"""
    logger.info("Preparing features for MPNet + LightGBM...")
    
    # Load data
    train_df = pd.read_parquet(config['data']['processed_train'])
    test_df = pd.read_parquet(config['data']['processed_test'])
    
    # Load embeddings
    embeddings_dir = config['paths']['embeddings_dir']
    train_mpnet = np.load(os.path.join(embeddings_dir, 'train_mpnet_768.npy'))
    test_mpnet = np.load(os.path.join(embeddings_dir, 'test_mpnet_768.npy'))
    train_clip = np.load(os.path.join(embeddings_dir, 'train_clip_512.npy'))
    test_clip = np.load(os.path.join(embeddings_dir, 'test_clip_512.npy'))
    train_effnet = np.load(os.path.join(embeddings_dir, 'train_effnet_1792.npy'))
    test_effnet = np.load(os.path.join(embeddings_dir, 'test_effnet_1792.npy'))
    
    # Load structured features
    features_dir = config['paths']['features_dir']
    train_struct = pd.read_parquet(os.path.join(features_dir, 'train_structured.parquet'))
    test_struct = pd.read_parquet(os.path.join(features_dir, 'test_structured.parquet'))
    
    # Encode categorical features
    categorical_cols = ['unit_type', 'brand']
    label_encoders = {}
    
    for col in categorical_cols:
        le = LabelEncoder()
        train_struct[f'{col}_encoded'] = le.fit_transform(train_struct[col].fillna('unknown'))
        test_struct[f'{col}_encoded'] = le.transform(test_struct[col].fillna('unknown').apply(
            lambda x: x if x in le.classes_ else 'unknown'
        ))
        label_encoders[col] = le
    
    # Select structured features
    struct_features = [
        'pack_count', 'unit_value', 'text_length',
        'is_organic', 'is_gourmet', 'is_premium', 'is_pack', 'is_gift',
        'unit_type_encoded', 'brand_encoded'
    ]
    
    # Fill missing values
    train_struct['unit_value'] = train_struct['unit_value'].fillna(1.0)
    test_struct['unit_value'] = test_struct['unit_value'].fillna(1.0)
    
    # Combine features
    train_features = np.hstack([
        train_mpnet,
        train_clip,
        train_effnet,
        train_struct[struct_features].values
    ])
    
    test_features = np.hstack([
        test_mpnet,
        test_clip,
        test_effnet,
        test_struct[struct_features].values
    ])
    
    logger.info(f"Feature shapes - Train: {train_features.shape}, Test: {test_features.shape}")
    
    return train_features, test_features, train_df, test_df


def train_lgb_cv(train_features, train_df):
    """Train LightGBM with cross-validation"""
    logger.info("Training MPNet + LightGBM baseline...")
    
    # Prepare target
    y_train = train_df['log_price'].values
    
    # LightGBM parameters
    lgb_params = {
        'objective': 'regression',
        'metric': config['mpnet_lgb']['metric'],
        'num_leaves': config['mpnet_lgb']['num_leaves'],
        'max_depth': config['mpnet_lgb']['max_depth'],
        'learning_rate': config['mpnet_lgb']['learning_rate'],
        'feature_fraction': config['mpnet_lgb']['feature_fraction'],
        'bagging_fraction': config['mpnet_lgb']['bagging_fraction'],
        'bagging_freq': config['mpnet_lgb']['bagging_freq'],
        'min_child_samples': config['mpnet_lgb']['min_child_samples'],
        'seed': config['training']['seed'],
        'n_jobs': -1,
        'verbose': -1
    }
    
    # Out-of-fold predictions
    oof_predictions = np.zeros(len(train_df))
    models = []
    metrics_per_fold = []
    
    # Cross-validation
    for fold in range(config['training']['n_folds']):
        logger.info(f"\nTraining Fold {fold + 1}/{config['training']['n_folds']}")
        
        # Split data
        train_idx = train_df[train_df['fold'] != fold].index
        val_idx = train_df[train_df['fold'] == fold].index
        
        X_train, X_val = train_features[train_idx], train_features[val_idx]
        y_train_fold, y_val_fold = y_train[train_idx], y_train[val_idx]
        
        # Create datasets
        train_set = lgb.Dataset(X_train, y_train_fold)
        val_set = lgb.Dataset(X_val, y_val_fold, reference=train_set)
        
        # Train model
        model = lgb.train(
            lgb_params,
            train_set,
            num_boost_round=config['mpnet_lgb']['n_estimators'],
            valid_sets=[train_set, val_set],
            valid_names=['train', 'val'],
            callbacks=[
                lgb.early_stopping(config['mpnet_lgb']['early_stopping_rounds']),
                lgb.log_evaluation(config['mpnet_lgb']['verbose'])
            ]
        )
        
        # Make predictions
        val_pred = model.predict(X_val, num_iteration=model.best_iteration)
        oof_predictions[val_idx] = val_pred
        
        # Evaluate
        fold_metrics = evaluate_predictions(y_val_fold, val_pred, target_transform='log1p')
        metrics_per_fold.append(fold_metrics)
        logger.info(f"Fold {fold + 1} - SMAPE: {fold_metrics['smape']:.4f}")
        
        # Save model
        models_dir = config['paths']['models_dir']
        os.makedirs(models_dir, exist_ok=True)
        model_path = os.path.join(models_dir, f'mpnet_lgb_fold{fold}.txt')
        model.save_model(model_path)
        models.append(model)
    
    # Overall metrics
    overall_metrics = evaluate_predictions(y_train, oof_predictions, target_transform='log1p')
    logger.info(f"\nOverall CV - SMAPE: {overall_metrics['smape']:.4f}")
    
    # Save OOF predictions
    oof_dir = config['paths']['oof_dir']
    os.makedirs(oof_dir, exist_ok=True)
    np.save(os.path.join(oof_dir, 'mpnet_lgb_oof.npy'), oof_predictions)
    
    # Save metrics
    metrics_summary = {
        'overall': overall_metrics,
        'per_fold': metrics_per_fold,
        'mean_smape': np.mean([m['smape'] for m in metrics_per_fold]),
        'std_smape': np.std([m['smape'] for m in metrics_per_fold])
    }
    
    with open(os.path.join(config['paths']['oof_dir'], 'mpnet_lgb_metrics.json'), 'w') as f:
        json.dump(metrics_summary, f, indent=2)
    
    return models, oof_predictions


def predict_test(models, test_features):
    """Generate test predictions"""
    logger.info("Generating test predictions...")
    
    test_preds = np.zeros(len(test_features))
    
    for i, model in enumerate(models):
        pred = model.predict(test_features, num_iteration=model.best_iteration)
        test_preds += pred / len(models)
    
    return test_preds


def main():
    # Prepare features
    train_features, test_features, train_df, test_df = prepare_features()
    
    # Train models
    models, oof_predictions = train_lgb_cv(train_features, train_df)
    
    # Generate test predictions
    test_predictions = predict_test(models, test_features)
    
    # Save test predictions (log scale)
    np.save(os.path.join(config['paths']['oof_dir'], 'mpnet_lgb_test_log.npy'), test_predictions)
    
    # Convert to original scale and save submission format
    test_df['price'] = np.expm1(test_predictions)
    test_df['price'] = test_df['price'].clip(lower=0.01)  # Ensure positive prices
    
    # Save baseline submission
    submission_dir = config['paths']['submission_dir']
    os.makedirs(submission_dir, exist_ok=True)
    test_df[['sample_id', 'price']].to_csv(
        os.path.join(submission_dir, 'mpnet_lgb_baseline.csv'), 
        index=False
    )
    
    logger.info("MPNet + LightGBM baseline training complete!")


if __name__ == "__main__":
    main()
