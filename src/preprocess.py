import os
import numpy as np
import pandas as pd
from pathlib import Path
import yaml
import logging
from tqdm import tqdm

from utils import (
    set_seed, safe_load_csv, parse_catalog_content, 
    create_folds, get_image_path, logger
)

# Load configuration
with open('configs/config.yaml', 'r') as f:
    config = yaml.safe_load(f)

# Set random seed
set_seed(config['training']['seed'])


def preprocess_data():
    """Main preprocessing pipeline"""
    
    # Load data
    logger.info("Loading raw data...")
    train_df = safe_load_csv(config['data']['train_csv'])
    test_df = safe_load_csv(config['data']['test_csv'])
    
    # Process catalog content
    logger.info("Parsing catalog content...")
    train_features = []
    test_features = []
    
    for idx, row in tqdm(train_df.iterrows(), total=len(train_df), desc="Processing train"):
        features = parse_catalog_content(row['catalog_content'])
        features['sample_id'] = row['sample_id']
        features['price'] = row['price']
        features['image_link'] = row['image_link']
        train_features.append(features)
    
    for idx, row in tqdm(test_df.iterrows(), total=len(test_df), desc="Processing test"):
        features = parse_catalog_content(row['catalog_content'])
        features['sample_id'] = row['sample_id']
        features['image_link'] = row['image_link']
        test_features.append(features)
    
    # Convert to DataFrames
    train_processed = pd.DataFrame(train_features)
    test_processed = pd.DataFrame(test_features)
    
    # Add image paths
    logger.info("Adding image paths...")
    train_processed = train_processed.reset_index(drop=True)
    test_processed = test_processed.reset_index(drop=True)
    train_processed['image_path'] = train_processed.apply(
        lambda row: get_image_path(row, config['data']['train_images']), axis=1
    )
    test_processed['image_path'] = test_processed.apply(
        lambda row: get_image_path(row, config['data']['test_images']), axis=1
    )
    
    # Handle missing images
    train_missing = train_processed['image_path'].isna().sum()
    test_missing = test_processed['image_path'].isna().sum()
    logger.info(f"Missing images - Train: {train_missing}, Test: {test_missing}")
    
    # Add log price and create folds for train
    logger.info("Creating target transform and CV folds...")
    train_processed['log_price'] = np.log1p(train_processed['price'])
    train_processed = create_folds(
        train_processed, 
        n_folds=config['training']['n_folds'],
        target_col='log_price',
        n_bins=config['training']['cv_bins'],
        seed=config['training']['seed']
    )
    
    # Convert bullet points to string for parquet storage
    train_processed['bullet_points_str'] = train_processed['bullet_points'].apply(
        lambda x: ' | '.join(x) if isinstance(x, list) else ''
    )
    test_processed['bullet_points_str'] = test_processed['bullet_points'].apply(
        lambda x: ' | '.join(x) if isinstance(x, list) else ''
    )
    
    # Select columns to save
    columns_to_save = [
        'sample_id', 'title', 'bullet_points_str', 'description', 
        'pack_count', 'unit_value', 'unit_type', 'brand',
        'is_organic', 'is_gourmet', 'is_premium', 'is_pack', 'is_gift',
        'text_length', 'image_path', 'image_link'
    ]
    
    train_columns = columns_to_save + ['price', 'log_price', 'fold', 'price_bucket']
    test_columns = columns_to_save
    
    # Save processed data
    logger.info("Saving processed data...")
    os.makedirs(os.path.dirname(config['data']['processed_train']), exist_ok=True)
    
    train_processed[train_columns].to_parquet(config['data']['processed_train'], index=False)
    test_processed[test_columns].to_parquet(config['data']['processed_test'], index=False)
    
    # Print summary statistics
    logger.info("\nProcessing complete!")
    logger.info(f"Train shape: {train_processed.shape}")
    logger.info(f"Test shape: {test_processed.shape}")
    logger.info(f"\nPrice statistics:")
    logger.info(f"Min: ${train_processed['price'].min():.2f}")
    logger.info(f"Max: ${train_processed['price'].max():.2f}")
    logger.info(f"Mean: ${train_processed['price'].mean():.2f}")
    logger.info(f"Median: ${train_processed['price'].median():.2f}")
    
    # Save structured features separately for quick access
    features_dir = config['paths']['features_dir']
    os.makedirs(features_dir, exist_ok=True)
    
    structured_features = [
        'sample_id', 'pack_count', 'unit_value', 'unit_type', 'brand',
        'is_organic', 'is_gourmet', 'is_premium', 'is_pack', 'is_gift', 'text_length'
    ]
    
    train_processed[structured_features].to_parquet(
        os.path.join(features_dir, 'train_structured.parquet'), index=False
    )
    test_processed[structured_features].to_parquet(
        os.path.join(features_dir, 'test_structured.parquet'), index=False
    )


if __name__ == "__main__":
    preprocess_data()
