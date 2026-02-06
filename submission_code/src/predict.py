import os
import numpy as np
import pandas as pd
import yaml
import json
from pathlib import Path

from utils import set_seed, logger

# Load configuration
with open('configs/config.yaml', 'r') as f:
    config = yaml.safe_load(f)

# Set seed
set_seed(config['training']['seed'])


def create_submission():
    """Create final submission file"""
    logger.info("Creating final submission...")
    
    # Load test data
    test_df = pd.read_parquet(config['data']['processed_test'])
    
    # Load all test predictions
    oof_dir = config['paths']['oof_dir']
    
    test_predictions = {
        'mpnet_lgb': np.load(os.path.join(oof_dir, 'mpnet_lgb_test_log.npy')),
        'deberta': np.load(os.path.join(oof_dir, 'deberta_test_log.npy')),
        'effnet': np.load(os.path.join(oof_dir, 'effnet_test_log.npy')),
        'fusion': np.load(os.path.join(oof_dir, 'fusion_test_log.npy')),
        'meta_lgb': np.load(os.path.join(oof_dir, 'meta_lgb_test_log.npy'))
    }
    
    # Primary prediction: meta-learner
    final_predictions_log = test_predictions['meta_lgb']
    
    # Backup: weighted ensemble
    weights = config['ensemble']
    weighted_pred_log = (
        weights['fusion'] * test_predictions['fusion'] +
        weights['deberta'] * test_predictions['deberta'] +
        weights['mpnet_lgb'] * test_predictions['mpnet_lgb'] +
        weights['effnet'] * test_predictions['effnet']
    )
    
    # Compare predictions
    logger.info("Prediction statistics (log scale):")
    for name, preds in test_predictions.items():
        logger.info(f"{name}: mean={np.mean(preds):.4f}, std={np.std(preds):.4f}")
    
    # Convert to original scale
    final_predictions = np.expm1(final_predictions_log)
    weighted_predictions = np.expm1(weighted_pred_log)
    
    # Clip to ensure positive prices
    final_predictions = np.clip(final_predictions, 0.01, None)
    weighted_predictions = np.clip(weighted_predictions, 0.01, None)
    
    # Check calibration
    logger.info(f"\nFinal predictions (original scale):")
    logger.info(f"Meta-learner: mean=${np.mean(final_predictions):.2f}, "
               f"median=${np.median(final_predictions):.2f}")
    logger.info(f"Weighted ensemble: mean=${np.mean(weighted_predictions):.2f}, "
               f"median=${np.median(weighted_predictions):.2f}")
    
    # Create submission dataframe
    submission = pd.DataFrame({
        'sample_id': test_df['sample_id'],
        'price': final_predictions
    })
    
    # Save submissions
    submission_dir = config['paths']['submission_dir']
    os.makedirs(submission_dir, exist_ok=True)
    
    # Primary submission
    submission.to_csv(os.path.join(submission_dir, 'test_out.csv'), index=False)
    logger.info(f"Primary submission saved to {submission_dir}/test_out.csv")
    
    # Backup submission with weighted ensemble
    submission_weighted = submission.copy()
    submission_weighted['price'] = weighted_predictions
    submission_weighted.to_csv(os.path.join(submission_dir, 'test_out_weighted.csv'), index=False)
    
    # Save all individual model predictions for analysis
    for name, preds_log in test_predictions.items():
        preds = np.expm1(preds_log)
        preds = np.clip(preds, 0.01, None)
        
        submission_model = submission.copy()
        submission_model['price'] = preds
        submission_model.to_csv(
            os.path.join(submission_dir, f'test_out_{name}.csv'), 
            index=False
        )
    
    # Final checks
    logger.info("\nSubmission validation:")
    logger.info(f"Number of predictions: {len(submission)}")
    logger.info(f"All prices positive: {(submission['price'] > 0).all()}")
    logger.info(f"Price range: ${submission['price'].min():.2f} - ${submission['price'].max():.2f}")
    
    # Copy to dataset folder as required
    import shutil
    shutil.copy(
        os.path.join(submission_dir, 'test_out.csv'),
        'dataset/test_out.csv'
    )
    logger.info("\nFinal submission copied to dataset/test_out.csv")
    
    # Save prediction summary
    summary = {
        'model_performance': {},
        'final_stats': {
            'mean_price': float(np.mean(final_predictions)),
            'median_price': float(np.median(final_predictions)),
            'min_price': float(np.min(final_predictions)),
            'max_price': float(np.max(final_predictions))
        }
    }
    
    # Load model metrics
    for model in ['mpnet_lgb', 'deberta', 'effnet', 'fusion', 'meta_lgb']:
        metrics_file = os.path.join(oof_dir, f'{model}_metrics.json')
        if os.path.exists(metrics_file):
            with open(metrics_file, 'r') as f:
                metrics = json.load(f)
                summary['model_performance'][model] = {
                    'cv_smape': metrics['overall']['smape'],
                    'mean_fold_smape': metrics['mean_smape']
                }
    
    with open(os.path.join(submission_dir, 'prediction_summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)
    
    logger.info("\nPrediction complete!")


if __name__ == "__main__":
    create_submission()
