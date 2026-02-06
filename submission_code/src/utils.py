import os
import re
import json
import pickle
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import logging
from functools import partial
import multiprocessing
from tqdm import tqdm
import requests
import urllib.request
import time
from urllib.error import URLError

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def set_seed(seed: int = 42):
    """Set random seeds for reproducibility"""
    import random
    import torch
    
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def safe_load_csv(filepath: str, **kwargs) -> pd.DataFrame:
    """Safely load CSV with error handling"""
    try:
        df = pd.read_csv(filepath, **kwargs)
        logger.info(f"Loaded {filepath} with shape {df.shape}")
        return df
    except Exception as e:
        logger.error(f"Error loading {filepath}: {e}")
        raise


def save_pickle(obj: Any, filepath: str):
    """Save object as pickle"""
    Path(filepath).parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, 'wb') as f:
        pickle.dump(obj, f)
    logger.info(f"Saved pickle to {filepath}")


def load_pickle(filepath: str) -> Any:
    """Load pickle file"""
    with open(filepath, 'rb') as f:
        obj = pickle.load(f)
    return obj


def download_image_with_retry(image_link: str, save_path: str, max_retries: int = 3):
    """Download image with retry logic"""
    if os.path.exists(save_path):
        return True
    
    for attempt in range(max_retries):
        try:
            urllib.request.urlretrieve(image_link, save_path)
            return True
        except (URLError, Exception) as e:
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)  # Exponential backoff
            else:
                logger.warning(f"Failed to download {image_link}: {e}")
                return False


def download_images(image_links: List[str], save_folder: str, n_workers: int = 8):
    """Download images in parallel with progress bar"""
    Path(save_folder).mkdir(parents=True, exist_ok=True)
    
    def download_single(link_idx):
        link, idx = link_idx
        if pd.isna(link) or not isinstance(link, str):
            return False
        
        filename = Path(link).name
        save_path = os.path.join(save_folder, filename)
        return download_image_with_retry(link, save_path)
    
    with multiprocessing.Pool(n_workers) as pool:
        results = list(tqdm(
            pool.imap(download_single, enumerate(image_links)),
            total=len(image_links),
            desc="Downloading images"
        ))
    
    success_count = sum(results)
    logger.info(f"Downloaded {success_count}/{len(image_links)} images")


def parse_catalog_content(text: str) -> Dict[str, Any]:
    """Extract structured features from catalog content"""
    if pd.isna(text):
        return {
            'title': '',
            'bullet_points': [],
            'description': '',
            'pack_count': 1,
            'unit_value': np.nan,
            'unit_type': 'unknown',
            'brand': 'unknown',
            'is_organic': 0,
            'is_gourmet': 0,
            'is_premium': 0,
            'is_pack': 0,
            'is_gift': 0,
            'text_length': 0
        }
    
    features = {}
    
    # Extract title
    title_match = re.search(r'Item Name:\s*([^\n]+)', text)
    features['title'] = title_match.group(1).strip() if title_match else ''
    
    # Extract bullet points
    bullet_points = re.findall(r'Bullet Point \d+:\s*([^\n]+)', text)
    features['bullet_points'] = bullet_points
    
    # Extract description
    desc_match = re.search(r'Product Description:\s*(.*?)(?=Value:|$)', text, re.DOTALL)
    features['description'] = desc_match.group(1).strip() if desc_match else ''
    
    # Extract value and unit
    value_match = re.search(r'Value:\s*([\d.]+)', text)
    unit_match = re.search(r'Unit:\s*(\w+)', text)
    
    features['unit_value'] = float(value_match.group(1)) if value_match else np.nan
    features['unit_type'] = unit_match.group(1).lower() if unit_match else 'unknown'
    
    # Extract pack count
    pack_patterns = [
        r'(\d+)\s*(?:pack|packs|ct|count|pk)',
        r'pack of\s*(\d+)',
        r'(\d+)\s*x\s*\d+',
        r'case of\s*(\d+)'
    ]
    
    pack_count = 1
    text_lower = text.lower()
    for pattern in pack_patterns:
        match = re.search(pattern, text_lower)
        if match:
            pack_count = int(match.group(1))
            break
    features['pack_count'] = pack_count
    
    # Extract brand (heuristic: first few words of title)
    if features['title']:
        # Common brand extraction patterns
        brand_words = features['title'].split()[:3]
        brand = ' '.join(brand_words).split(',')[0].split('-')[0].strip()
        features['brand'] = brand if brand else 'unknown'
    else:
        features['brand'] = 'unknown'
    
    # Extract flags
    text_lower = text.lower()
    features['is_organic'] = int('organic' in text_lower)
    features['is_gourmet'] = int('gourmet' in text_lower)
    features['is_premium'] = int('premium' in text_lower or 'deluxe' in text_lower)
    features['is_pack'] = int('pack' in text_lower or 'bundle' in text_lower)
    features['is_gift'] = int('gift' in text_lower)
    
    # Text length
    features['text_length'] = len(text)
    
    return features


def create_folds(df: pd.DataFrame, n_folds: int = 5, target_col: str = 'log_price', 
                 n_bins: int = 10, seed: int = 42) -> pd.DataFrame:
    """Create stratified folds based on target quantiles"""
    from sklearn.model_selection import StratifiedKFold
    
    # Create price buckets for stratification
    df['price_bucket'] = pd.qcut(df[target_col], q=n_bins, labels=False, duplicates='drop')
    
    # Initialize fold column
    df['fold'] = -1
    
    # Create stratified folds
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    
    for fold, (train_idx, val_idx) in enumerate(skf.split(df, df['price_bucket'])):
        df.loc[val_idx, 'fold'] = fold
    
    logger.info(f"Created {n_folds} stratified folds")
    return df


def get_image_path(row: pd.Series, image_dir: str) -> str:
    """Get local image path from image_link"""
    if pd.isna(row['image_link']):
        return None
    
    # Images are named by DataFrame index (0.jpg, 1.jpg, etc.)
    # We need to get the index from the row
    if hasattr(row, 'name'):
        idx = row.name  # This is the DataFrame index
        image_path = os.path.join(image_dir, f"{idx}.jpg")
        
        if os.path.exists(image_path):
            return image_path
    
    return None

