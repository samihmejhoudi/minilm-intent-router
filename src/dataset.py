"""
Dataset class for intent classification
"""
import json
import torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer


class IntentDataset(Dataset):
    """PyTorch Dataset for intent classification"""

    def __init__(self, data_path, tokenizer, max_length=64):
        """
        Args:
            data_path: Path to JSON file with training data
            tokenizer: Hugging Face tokenizer
            max_length: Maximum sequence length
        """
        self.tokenizer = tokenizer
        self.max_length = max_length

        # Load data
        with open(data_path, 'r', encoding='utf-8') as f:
            self.data = json.load(f)

        # Load intent mapping
        with open('data/processed/intent_mapping.json', 'r') as f:
            self.intent_to_id = json.load(f)

        print(f"Loaded {len(self.data)} samples from {data_path}")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        """Get a single training example"""
        sample = self.data[idx]
        text = sample['text']
        intent = sample['intent']

        # Convert intent to label ID
        label = self.intent_to_id[intent]

        # Tokenize text
        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )

        return {
            'input_ids': encoding['input_ids'].squeeze(0),
            'attention_mask': encoding['attention_mask'].squeeze(0),
            'labels': torch.tensor(label, dtype=torch.long)
        }


def load_intent_mapping():
    """Load intent to ID mapping"""
    with open('data/processed/intent_mapping.json', 'r') as f:
        return json.load(f)


def get_id_to_intent_mapping():
    """Get reverse mapping (ID to intent name)"""
    intent_to_id = load_intent_mapping()
    return {v: k for k, v in intent_to_id.items()}