# src/run_efficientnet_only.py
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

from src.feature_extractor import reduce_embeddings_pca

if __name__ == "__main__":
    reduce_embeddings_pca()
