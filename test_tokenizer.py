# save as test_tokenizer.py
from transformers import AutoTokenizer
import os

# Set cache dir explicitly
os.environ['TRANSFORMERS_CACHE'] = './model_cache'

print("Attempting to load DeBERTa tokenizer...")

try:
    tokenizer = AutoTokenizer.from_pretrained(
        "microsoft/deberta-v3-base",
        cache_dir="./model_cache",
        local_files_only=False,  # Allow downloading
        trust_remote_code=False
    )
    print("Tokenizer loaded successfully!")
    
    # Test tokenization
    text = "This is a test"
    tokens = tokenizer(text)
    print(f"Tokenization test: {tokens}")
    
except Exception as e:
    print(f"Error: {e}")
    import traceback
    traceback.print_exc()
