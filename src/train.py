"""
Training script for intent classification model
"""
import yaml
import torch
import json
import os
import shutil
from pathlib import Path
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer
)
from sklearn.metrics import accuracy_score, f1_score
import numpy as np

from dataset import IntentDataset, load_intent_mapping


def load_config():
    """Load configuration"""
    with open('config.yaml', 'r') as f:
        return yaml.safe_load(f)


def compute_metrics(eval_pred):
    """Compute metrics for evaluation"""
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)

    accuracy = accuracy_score(labels, predictions)
    macro_f1 = f1_score(labels, predictions, average='macro')

    return {
        'accuracy': accuracy,
        'macro_f1': macro_f1
    }


def train_model():
    """Main training function"""
    print("=" * 60)
    print("INTENT ROUTER TRAINING")
    print("=" * 60)

    # Load config
    config = load_config()
    model_config = config['model']
    training_config = config['training']

    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nUsing device: {device}")

    # Check for local model first
    local_model_path = 'models/minilm-base'

    # Load tokenizer
    if os.path.exists(local_model_path):
        print(f"\nLoading tokenizer from local: {local_model_path}")
        tokenizer = AutoTokenizer.from_pretrained(local_model_path)
    else:
        print(f"\nDownloading tokenizer: {model_config['name']}")
        print("Note: If this fails in China, run: python src/download_model.py")
        tokenizer = AutoTokenizer.from_pretrained(model_config['name'])

    # Load datasets
    print("\nLoading datasets...")
    train_dataset = IntentDataset(
        'data/processed/train.json',
        tokenizer,
        max_length=model_config['max_length']
    )

    val_dataset = IntentDataset(
        'data/processed/val.json',
        tokenizer,
        max_length=model_config['max_length']
    )

    # Load model
    num_labels = model_config['num_labels']
    print(f"\nLoading model with {num_labels} labels...")

    if os.path.exists(local_model_path):
        print(f"Loading model from local: {local_model_path}")
        model = AutoModelForSequenceClassification.from_pretrained(
            local_model_path,
            num_labels=num_labels
        )
    else:
        print(f"Downloading model: {model_config['name']}")
        print("Note: If this fails in China, run: python src/download_model.py")
        model = AutoModelForSequenceClassification.from_pretrained(
            model_config['name'],
            num_labels=num_labels
        )

    model.to(device)

    # Training arguments
    output_dir = Path('models/checkpoints')
    output_dir.mkdir(parents=True, exist_ok=True)

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=training_config['num_epochs'],
        per_device_train_batch_size=training_config['batch_size'],
        per_device_eval_batch_size=training_config['batch_size'],
        learning_rate=training_config['learning_rate'],
        weight_decay=training_config['weight_decay'],
        warmup_steps=training_config['warmup_steps'],
        logging_dir='models/logs',
        logging_steps=50,
        eval_strategy='epoch',
        save_strategy='epoch',
        load_best_model_at_end=True,
        metric_for_best_model='macro_f1',
        greater_is_better=True,
        save_total_limit=2,
        report_to='none',
    )

    # Create trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics,
    )

    # Train
    print("\n" + "=" * 60)
    print("STARTING TRAINING")
    print("=" * 60 + "\n")

    trainer.train()


    print("\n" + "=" * 60)
    print("LOADING BEST CHECKPOINT MANUALLY")
    print("=" * 60)

    # Find all checkpoint folders
    checkpoints_dir = Path('models/checkpoints')
    checkpoint_folders = []

    if checkpoints_dir.exists():
        checkpoint_folders = [d for d in checkpoints_dir.iterdir() if d.is_dir()]

    if not checkpoint_folders:
        print(" No checkpoints found! Using current model...")
        best_model = model
    else:
        # Sort by folder name (checkpoint-1, checkpoint-2, etc.)
        try:
            checkpoint_folders.sort(key=lambda x: int(x.name.split('-')[-1]) if '-' in x.name else 0)
        except:
            checkpoint_folders.sort()

        best_checkpoint = checkpoint_folders[-1]  # Last checkpoint should be best
        print(f"✅ Loading best checkpoint from: {best_checkpoint}")


        best_model = AutoModelForSequenceClassification.from_pretrained(
            str(best_checkpoint),
            num_labels=num_labels,
            local_files_only=True
        )

    # Save final model
    final_model_path = Path('models/final_model')
    if final_model_path.exists():
        shutil.rmtree(final_model_path)
    final_model_path.mkdir(parents=True, exist_ok=True)

    print(f"\n Saving final model to {final_model_path}")

    # Save using the best model
    best_model.save_pretrained(str(final_model_path))
    tokenizer.save_pretrained(str(final_model_path))

    # Save training config
    config_path = final_model_path / 'training_config.json'
    with open(config_path, 'w') as f:
        json.dump(config, f, indent=2)

    print("\n" + "=" * 60)
    print("✅ TRAINING COMPLETE!")
    print("=" * 60)
    print(f"\nModel saved to: {final_model_path}")
    print(f"Number of labels: {num_labels}")
    print("\nNext steps:")
    print("  1. Run evaluation: python src/evaluate.py")
    print("  3. Start API: uvicorn api.main:app --reload")


if __name__ == "__main__":
    train_model()