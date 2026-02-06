#!/bin/bash
# Run baseline MPNet + LightGBM model

echo "Starting baseline model pipeline..."

# Set up environment
export PYTHONPATH="${PYTHONPATH}:$(pwd)"

# Step 1: Preprocess data
echo "Step 1: Preprocessing data..."
python src/preprocess.py

# Step 2: Extract features (text embeddings only for baseline)
echo "Step 2: Extracting MPNet embeddings..."
python -c "from src.feature_extractor import extract_mpnet_embeddings; extract_mpnet_embeddings()"

# Step 3: Train baseline model
echo "Step 3: Training MPNet + LightGBM baseline..."
python src/train_mpnet_lgb.py

echo "Baseline pipeline complete!"
echo "Check outputs/submission/mpnet_lgb_baseline.csv for predictions"
