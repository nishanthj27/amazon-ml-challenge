import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModel
import timm
import open_clip
from PIL import Image
from tqdm import tqdm
import yaml
import logging
from pathlib import Path
from sklearn.decomposition import PCA
import joblib

from utils import set_seed, logger, save_pickle, load_pickle

# Load configuration
with open('configs/config.yaml', 'r') as f:
    config = yaml.safe_load(f)

# Set device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
logger.info(f"Using device: {device}")

# Set seed
set_seed(config['training']['seed'])


class ImageDataset(Dataset):
    """Dataset for loading images"""
    
    def __init__(self, image_paths, transform=None):
        self.image_paths = image_paths
        self.transform = transform
        self.mean_image = None
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        image_path = self.image_paths[idx]
        
        # Handle missing images
        if pd.isna(image_path) or not os.path.exists(image_path):
            # Return zeros or use mean image
            if self.transform:
                dummy_img = Image.new('RGB', (224, 224), color=(128, 128, 128))
                return self.transform(dummy_img)
            else:
                return torch.zeros((3, 224, 224))
        
        try:
            image = Image.open(image_path).convert('RGB')
            image.load()
            if self.transform:
                image = self.transform(image)
            return image
        except Exception as e:
            logger.warning(f"Error loading image {image_path}: {e}")
            if self.transform:
                dummy_img = Image.new('RGB', (224, 224), color=(128, 128, 128))
                return self.transform(dummy_img)
            else:
                return torch.zeros((3, 224, 224))


def extract_mpnet_embeddings():
    """Extract MPNet embeddings for all text"""
    logger.info("Extracting MPNet embeddings...")
    
    # Load data
    train_df = pd.read_parquet(config['data']['processed_train'])
    test_df = pd.read_parquet(config['data']['processed_test'])
    
    # Combine text fields
    def create_text(row):
        text_parts = []
        if pd.notna(row.get('title', '')):
            text_parts.append(row['title'])
        if pd.notna(row.get('bullet_points_str', '')):
            text_parts.append(row['bullet_points_str'])
        if pd.notna(row.get('description', '')):
            text_parts.append(row['description'][:500])  # Limit description length
        return ' '.join(text_parts)
    
    train_texts = train_df.apply(create_text, axis=1).tolist()
    test_texts = test_df.apply(create_text, axis=1).tolist()
    
    # Load model
    model = SentenceTransformer(config['models']['mpnet_name'], device=device)
    
    # Extract embeddings
    batch_size = 64
    train_embeddings = model.encode(
        train_texts, 
        batch_size=batch_size, 
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True
    )
    
    test_embeddings = model.encode(
        test_texts, 
        batch_size=batch_size, 
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True
    )
    
    # Save embeddings
    embeddings_dir = config['paths']['embeddings_dir']
    os.makedirs(embeddings_dir, exist_ok=True)
    
    np.save(os.path.join(embeddings_dir, 'train_mpnet_768.npy'), train_embeddings)
    np.save(os.path.join(embeddings_dir, 'test_mpnet_768.npy'), test_embeddings)
    
    logger.info(f"MPNet embeddings saved - Train: {train_embeddings.shape}, Test: {test_embeddings.shape}")


def extract_clip_embeddings():
    """Extract CLIP image embeddings"""
    logger.info("Extracting CLIP embeddings...")
    
    # Load data
    train_df = pd.read_parquet(config['data']['processed_train'])
    test_df = pd.read_parquet(config['data']['processed_test'])
    
    # Load CLIP model
    model, _, preprocess = open_clip.create_model_and_transforms(
        'ViT-B-32', pretrained='openai', device=device
    )
    model.eval()
    
    # Create datasets
    train_dataset = ImageDataset(train_df['image_path'].tolist(), transform=preprocess)
    test_dataset = ImageDataset(test_df['image_path'].tolist(), transform=preprocess)
    
    train_loader = DataLoader(train_dataset, batch_size=64, num_workers=4, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=64, num_workers=4, pin_memory=True)
    
    # Extract embeddings
    def extract_features(loader):
        features = []
        with torch.no_grad():
            for batch in tqdm(loader, desc="Extracting CLIP features"):
                batch = batch.to(device)
                image_features = model.encode_image(batch)
                image_features = image_features / image_features.norm(dim=-1, keepdim=True)
                features.append(image_features.cpu().numpy())
        return np.vstack(features)
    
    train_clip = extract_features(train_loader)
    test_clip = extract_features(test_loader)
    
    # Save embeddings
    embeddings_dir = config['paths']['embeddings_dir']
    np.save(os.path.join(embeddings_dir, 'train_clip_512.npy'), train_clip)
    np.save(os.path.join(embeddings_dir, 'test_clip_512.npy'), test_clip)
    
    logger.info(f"CLIP embeddings saved - Train: {train_clip.shape}, Test: {test_clip.shape}")


def extract_efficientnet_embeddings():
    """Extract EfficientNet-B4 embeddings"""
    logger.info("Extracting EfficientNet embeddings...")
    
    # Load data
    train_df = pd.read_parquet(config['data']['processed_train'])
    test_df = pd.read_parquet(config['data']['processed_test'])
    
    # Load model
    model = timm.create_model(config['models']['efficientnet_name'], pretrained=True, num_classes=0)
    model = model.to(device)
    model.eval()
    
    # Get preprocessing
    data_config = timm.data.resolve_model_data_config(model)
    transforms = timm.data.create_transform(**data_config, is_training=False)
    
    # Create datasets
    train_dataset = ImageDataset(train_df['image_path'].tolist(), transform=transforms)
    test_dataset = ImageDataset(test_df['image_path'].tolist(), transform=transforms)
    
    train_loader = DataLoader(train_dataset, batch_size=32, num_workers=4, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=32, num_workers=4, pin_memory=True)
    
    # Extract embeddings
    def extract_features(loader):
        features = []
        with torch.no_grad():
            for batch in tqdm(loader, desc="Extracting EfficientNet features"):
                batch = batch.to(device)
                features_batch = model(batch)
                features.append(features_batch.cpu().numpy())
        return np.vstack(features)
    
    train_effnet = extract_features(train_loader)
    test_effnet = extract_features(test_loader)
    
    # Save embeddings
    embeddings_dir = config['paths']['embeddings_dir']
    np.save(os.path.join(embeddings_dir, 'train_effnet_1792.npy'), train_effnet)
    np.save(os.path.join(embeddings_dir, 'test_effnet_1792.npy'), test_effnet)
    
    logger.info(f"EfficientNet embeddings saved - Train: {train_effnet.shape}, Test: {test_effnet.shape}")


def reduce_embeddings_pca(variance_threshold=0.98):
    """Apply PCA to reduce embedding dimensions"""
    logger.info("Applying PCA to embeddings...")
    
    embeddings_dir = config['paths']['embeddings_dir']
    
    # Load embeddings
    train_mpnet = np.load(os.path.join(embeddings_dir, 'train_mpnet_768.npy'))
    train_clip = np.load(os.path.join(embeddings_dir, 'train_clip_512.npy'))
    train_effnet = np.load(os.path.join(embeddings_dir, 'train_effnet_1792.npy'))
    
    # Fit PCA on training data
    pca_models = {}
    
    for name, embeddings in [('mpnet', train_mpnet), ('clip', train_clip), ('effnet', train_effnet)]:
        pca = PCA(n_components=variance_threshold, random_state=config['training']['seed'])
        pca.fit(embeddings)
        pca_models[name] = pca
        
        n_components = pca.n_components_
        explained_var = pca.explained_variance_ratio_.sum()
        logger.info(f"{name}: {n_components} components explain {explained_var:.3f} variance")
    
    # Save PCA models
    joblib.dump(pca_models, os.path.join(embeddings_dir, 'pca_models.pkl'))
    
    # Transform and save reduced embeddings
    for split in ['train', 'test']:
        for name in ['mpnet', 'clip', 'effnet']:
            orig_path = os.path.join(embeddings_dir, f'{split}_{name}_*.npy')
            orig_files = list(Path(embeddings_dir).glob(f'{split}_{name}_*.npy'))
            if orig_files:
                embeddings = np.load(orig_files[0])
                reduced = pca_models[name].transform(embeddings)
                save_path = os.path.join(embeddings_dir, f'{split}_{name}_pca.npy')
                np.save(save_path, reduced)


def main():
    """Run all feature extraction"""
    extract_mpnet_embeddings()
    extract_clip_embeddings()
    extract_efficientnet_embeddings()
    reduce_embeddings_pca()
    logger.info("Feature extraction complete!")


if __name__ == "__main__":
    main()
