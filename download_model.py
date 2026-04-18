"""
NOTE: This script downloads the base MiniLM model.
You DON'T need to run this - the model is already in models/minilm-base/

Only run this if:
- Need to re-download for some reason
"""


import os
from transformers import AutoTokenizer, AutoModelForSequenceClassification


os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

MODEL_NAME = "microsoft/MiniLM-L12-H384-uncased"
SAVE_DIR = "models/minilm-classifier"

def download_model():
    print("=" * 50)
    print("Downloading MiniLM (China mirror)")
    print("=" * 50)

    os.makedirs(SAVE_DIR, exist_ok=True)

    print("1) Downloading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    tokenizer.save_pretrained(SAVE_DIR)

    print("2) Downloading model...")
    import os
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# MUST be set BEFORE transformers do anything
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

MODEL_NAME = "microsoft/MiniLM-L12-H384-uncased"
SAVE_DIR = "models/minilm-classifier"

def download_model():
    print("=" * 50)
    print("Downloading MiniLM (China mirror)")
    print("=" * 50)

    os.makedirs(SAVE_DIR, exist_ok=True)

    print("1) Downloading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    tokenizer.save_pretrained(SAVE_DIR)

    print("2) Downloading model...")
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=23
    )
    model.save_pretrained(SAVE_DIR)

    print("\n✅ DONE. Model saved to:", SAVE_DIR)

if __name__ == "__main__":
    download_model()
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=23
    )
    model.save_pretrained(SAVE_DIR)

    print("\n✅ DONE. Model saved to:", SAVE_DIR)

if __name__ == "__main__":
    download_model()