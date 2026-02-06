import os
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.preprocessing import StandardScaler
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


def prepare_stacking_features():
    """Prepare features for stacking"""
    logger.info("Preparing features for stacking...")
    
    # Load data
    train_df = pd.read_parquet(config['data']['processed_train'])
    test_df = pd.read_parquet(config['data']['processed_test'])
    
    # Load OOF predictions
    oof_dir = config['paths']['oof_dir']
    
    oof_predictions = {
        'mpnet_lgb': np.load(os.path.join(oof_dir, 'mpnet_lgb_oof.npy')),
        'deberta': np.load(os.path.join(oof_dir, 'deberta_oof.npy')),
        'effnet': np.load(os.path.join(oof_dir, 'effnet_oof.npy')),
        'fusion': np.load(os.path.join(oof_dir, 'fusion_oof.npy'))
    }
    
    # Load test predictions
    test_predictions = {
        'mpnet_lgb': np.load(os.path.join(oof_dir, 'mpnet_lgb_test_log.npy')),
        'deberta': np.load(os.path.join(oof_dir, 'deberta_test_log.npy')),
        'effnet': np.load(os.path.join(oof_dir, 'effnet_test_log.npy')),
        'fusion': np.load(os.path.join(oof_dir, 'fusion_test_log.npy'))
    }
    
    # Create stacking features
    train_stack = pd.DataFrame(oof_predictions)
    test_stack = pd.DataFrame(test_predictions)
    
    # Add prediction statistics
    train_stack['pred_mean'] = train_stack.mean(axis=1)
    train_stack['pred_std'] = train_stack.std(axis=1)
    train_stack['pred_min'] = train_stack.min(axis=1)
    train_stack['pred_max'] = train_stack.max(axis=1)
    
    test_stack['pred_mean'] = test_stack.mean(axis=1)
    test_stack['pred_std'] = test_stack.std(axis=1)
    test_stack['pred_min'] = test_stack.min(axis=1)
    test_stack['pred_max'] = test_stack.max(axis=1)
    
    # Add structured features
    features_dir = config['paths']['features_dir']
    train_struct = pd.read_parquet(os.path.join(features_dir, 'train_structured.parquet'))
    test_struct = pd.read_parquet(os.path.join(features_dir, 'test_structured.parquet'))
    
    # Select key structured features
    struct_features = ['pack_count', 'unit_value', 'text_length', 'is_premium', 'is_gift']
    
    for feat in struct_features:
        train_stack[feat] = train_struct[feat].fillna(0).values
        test_stack[feat] = test_struct[feat].fillna(0).values
    
    # Add brand target encoding
    brand_means = train_df.groupby('brand')['log_price'].mean()
    train_stack['brand_mean'] = train_struct['brand'].map(brand_means).fillna(train_df['log_price'].mean())
    test_stack['brand_mean'] = test_struct['brand'].map(brand_means).fillna(train_df['log_price'].mean())
    
    logger.info(f"Stacking features shape - Train: {train_stack.shape}, Test: {test_stack.shape}")
    
    return train_stack, test_stack, train_df, test_df


def train_meta_learner(train_features, train_df):
    """Train LightGBM meta-learner"""
    logger.info("Training meta-learner...")
    
    # Prepare target
    y_train = train_df['log_price'].values
    
    # LightGBM parameters
    lgb_params = {
        'objective': 'regression',
        'metric': 'mae',
        'num_leaves': config['meta_lgb']['num_leaves'],
        'max_depth': config['meta_lgb']['max_depth'],
        'learning_rate': config['meta_lgb']['learning_rate'],
        'feature_fraction': config['meta_lgb']['feature_fraction'],
        'bagging_fraction': config['meta_lgb']['bagging_fraction'],
        'seed': config['training']['seed'],
        'n_jobs': -1,
        'verbose': -1
    }
    
    # Out-of-fold predictions for stacking
    oof_meta = np.zeros(len(train_df))
    models = []
    metrics_per_fold = []
    
    # Stacking CV - must use same fold splits
    for fold in range(config['training']['n_folds']):
        logger.info(f"\nTraining Meta-learner Fold {fold + 1}/{config['training']['n_folds']}")
        
        # Use same fold splits as base models
        train_idx = train_df[train_df['fold'] != fold].index
        val_idx = train_df[train_df['fold'] == fold].index
        
        X_train, X_val = train_features.loc[train_idx], train_features.loc[val_idx]
        y_train_fold, y_val_fold = y_train[train_idx], y_train[val_idx]
        
        # Create datasets
        train_set = lgb.Dataset(X_train, y_train_fold)
        val_set = lgb.Dataset(X_val, y_val_fold, reference=train_set)
        
        # Train model
        model = lgb.train(
            lgb_params,
            train_set,
            num_boost_round=config['meta_lgb']['n_estimators'],
            valid_sets=[train_set, val_set],
            valid_names=['train', 'val'],
            callbacks=[
                lgb.early_stopping(config['meta_lgb']['early_stopping_rounds']),
                lgb.log_evaluation(100)
            ]
        )
        
        # Make predictions
        val_pred = model.predict(X_val, num_iteration=model.best_iteration)
        oof_meta[val_idx] = val_pred
        
        # Evaluate
        fold_metrics = evaluate_predictions(y_val_fold, val_pred, target_transform='log1p')
        metrics_per_fold.append(fold_metrics)
        logger.info(f"Fold {fold + 1} - SMAPE: {fold_metrics['smape']:.4f}")
        
        # Save model
        models_dir = config['paths']['models_dir']
        os.makedirs(models_dir, exist_ok=True)
        model_path = os.path.join(models_dir, f'meta_lgb_fold{fold}.txt')
        model.save_model(model_path)
        models.append(model)
    
    # Overall metrics
    overall_metrics = evaluate_predictions(y_train, oof_meta, target_transform='log1p')
    logger.info(f"\nOverall Meta-learner CV - SMAPE: {overall_metrics['smape']:.4f}")
    
    # Save OOF predictions
    oof_dir = config['paths']['oof_dir']
    np.save(os.path.join(oof_dir, 'meta_lgb_oof.npy'), oof_meta)
    
    # Save metrics
    metrics_summary = {
        'overall': overall_metrics,
        'per_fold': metrics_per_fold,
        'mean_smape': np.mean([m['smape'] for m in metrics_per_fold]),
        'std_smape': np.std([m['smape'] for m in metrics_per_fold])
    }
    
    with open(os.path.join(oof_dir, 'meta_lgb_metrics.json'), 'w') as f:
        json.dump(metrics_summary, f, indent=2)
    
    # Feature importance
    feature_names = train_features.columns.tolist()
    importance_df = pd.DataFrame()
    
    for i, model in enumerate(models):
        fold_importance = pd.DataFrame({
            'feature': feature_names,
            'importance': model.feature_importance(importance_type='gain'),
            'fold': i
        })
        importance_df = pd.concat([importance_df, fold_importance])
    
    # Average importance across folds
    mean_importance = importance_df.groupby('feature')['importance'].mean().sort_values(ascending=False)
    logger.info("\nTop 10 important features:")
    for feat, imp in mean_importance.head(10).items():
        logger.info(f"{feat}: {imp:.2f}")
    
    return models, oof_meta


def predict_test_meta(models, test_features):
    """Generate test predictions using meta-learner"""
    logger.info("Generating meta-learner test predictions...")
    
    test_preds = np.zeros(len(test_features))
    
    for i, model in enumerate(models):
        pred = model.predict(test_features, num_iteration=model.best_iteration)
        test_preds += pred / len(models)
    
    return test_preds


def main():
    # Prepare stacking features
    train_features, test_features, train_df, test_df = prepare_stacking_features()
    
    # Train meta-learner
    models, oof_meta = train_meta_learner(train_features, train_df)
    
    # Generate test predictions
    test_predictions = predict_test_meta(models, test_features)
    
    # Save test predictions
    np.save(os.path.join(config['paths']['oof_dir'], 'meta_lgb_test_log.npy'), test_predictions)
    
    # Compare all models
    logger.info("\nModel comparison:")
    oof_dir = config['paths']['oof_dir']
    
    models_to_compare = [
        ('MPNet+LGB', 'mpnet_lgb_oof.npy'),
        ('DeBERTa', 'deberta_oof.npy'),
        ('EfficientNet', 'effnet_oof.npy'),
        ('Fusion', 'fusion_oof.npy'),
        ('Meta-learner', 'meta_lgb_oof.npy')
    ]
    
    y_true = train_df['log_price'].values
    
    for model_name, oof_file in models_to_compare:
        oof_pred = np.load(os.path.join(oof_dir, oof_file))
        metrics = evaluate_predictions(y_true, oof_pred, target_transform='log1p')
        logger.info(f"{model_name}: SMAPE = {metrics['smape']:.4f}")
    
    logger.info("\nStacking complete!")


if __name__ == "__main__":
    main()
