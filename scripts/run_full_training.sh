#!/bin/bash
# Run full training pipeline

echo "Starting full training pipeline..."
echo "Expected runtime: 8-12 hours on GPU"

# Set up environment
export PYTHONPATH="${PYTHONPATH}:$(pwd)"
export CUDA_VISIBLE_DEVICES=0  # Use first GPU

# Step 1: Preprocess data
echo "Step 1/8: Preprocessing data..."
python src/preprocess.py

# Step 2: Extract all features
echo "Step 2/8: Extracting features..."
python src/feature_extractor.py

# Step 3: Train baseline
echo "Step 3/8: Training MPNet + LightGBM..."
python src/train_mpnet_lgb.py

# Step 4: Train DeBERTa
echo "Step 4/8: Fine-tuning DeBERTa..."
python src/train_deberta.py

# Step 5: Train EfficientNet
echo "Step 5/8: Fine-tuning EfficientNet..."
python src/train_effnet.py

# Step 6: Train fusion model
echo "Step 6/8: Training fusion model..."
python src/train_fusion.py

# Step 7: Train stacking
echo "Step 7/8: Training meta-learner..."
python src/train_stack.py

# Step 8: Generate predictions
echo "Step 8/8: Generating final predictions..."
python src/predict.py

echo "Full pipeline complete!"
echo "Final submission: dataset/test_out.csv"
