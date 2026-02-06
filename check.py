# save as test_deberta_minimal.py
import os
import sys
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

logger.info("Starting minimal DeBERTa test...")

try:
    # Test imports one by one
    logger.info("Importing torch...")
    import torch
    logger.info(f"Torch imported, version: {torch.__version__}")
    
    logger.info("Importing transformers...")
    import transformers
    logger.info(f"Transformers imported, version: {transformers.__version__}")
    
    logger.info("Importing AutoTokenizer...")
    from transformers import AutoTokenizer
    logger.info("AutoTokenizer imported")
    
    # Clear any GPU cache
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        logger.info("GPU cache cleared")
    
    # Try loading tokenizer
    logger.info("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        "microsoft/deberta-v3-base",
        cache_dir="./model_cache"
    )
    logger.info("Tokenizer loaded!")
    
    # Now try loading model
    logger.info("Loading model...")
    from transformers import AutoModelForSequenceClassification
    
    # Don't load to GPU yet
    model = AutoModelForSequenceClassification.from_pretrained(
        "microsoft/deberta-v3-base",
        num_labels=1,
        problem_type="regression",
        cache_dir="./model_cache"
    )
    logger.info(f"Model loaded! Parameters: {sum(p.numel() for p in model.parameters())/1e6:.1f}M")
    
except Exception as e:
    logger.error(f"Error: {e}")
    import traceback
    traceback.print_exc()
