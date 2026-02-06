# Smart Product Pricing Challenge

## Overview
This repository implements a multimodal ensemble approach for the Smart Product Pricing Challenge, predicting product prices from text descriptions and images using state-of-the-art deep learning and gradient boosting methods.

## Requirements
- GPU: NVIDIA GPU with 16GB+ VRAM (24GB recommended)
- CPU: 8+ cores, 32GB+ RAM
- Python 3.10+
- CUDA 11.7+ with cuDNN

## Installation
```bash
# Clone repository
git clone <repository>
cd pricing_challenge

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install requirements
pip install -r requirements.txt

# Download CLIP model (if needed)
python -c "import open_clip; open_clip.create_model_and_transforms('ViT-B-32', pretrained='openai')"
