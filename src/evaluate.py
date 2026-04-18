"""
Evaluation script with confusion matrix and detailed metrics
"""
import yaml
import torch
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from transformers import AutoTokenizer, BertConfig, BertForSequenceClassification
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    accuracy_score
)

from dataset import IntentDataset, get_id_to_intent_mapping


def load_config():
    """Load configuration"""
    with open('config.yaml', 'r') as f:
        return yaml.safe_load(f)


def evaluate_model():
    """Evaluate trained model on test set"""
    print("=" * 60)
    print("MODEL EVALUATION")
    print("=" * 60)

    # Load config
    config = load_config()
    model_path = Path('models/final_model')
    local_base_path = Path('models/minilm-base')

    if not model_path.exists():
        print("\n Error: No trained model found!")
        print("Please run: python src/train.py first")
        return

    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nUsing device: {device}")

    # Load tokenizer from trained model
    print(f"\nLoading tokenizer from {model_path}...")
    tokenizer = AutoTokenizer.from_pretrained(str(model_path))

    # Load the config from LOCAL base model
    print(f"Loading model configuration from local base model...")
    base_config = BertConfig.from_pretrained(str(local_base_path))
    base_config.num_labels = config['model']['num_labels']

    print(f"Model architecture: {base_config.hidden_size} hidden size, {base_config.num_hidden_layers} layers")
    print(f"Number of labels: {base_config.num_labels}")

    # Load trained model weights
    print(f"\nLoading trained model from {model_path}...")
    model = BertForSequenceClassification.from_pretrained(
        str(model_path),
        config=base_config,
        local_files_only=True
    )
    model.to(device)
    model.eval()

    # Load test dataset
    print("\nLoading test data...")
    test_dataset = IntentDataset(
        'data/processed/test.json',
        tokenizer,
        max_length=config['model']['max_length']
    )

    # Get predictions
    print("\nRunning inference on test set...")
    all_predictions = []
    all_labels = []
    all_probs = []

    with torch.no_grad():
        for i in range(len(test_dataset)):
            sample = test_dataset[i]

            input_ids = sample['input_ids'].unsqueeze(0).to(device)
            attention_mask = sample['attention_mask'].unsqueeze(0).to(device)
            label = sample['labels'].item()

            # Get model output
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits
            probs = torch.softmax(logits, dim=-1)

            prediction = torch.argmax(logits, dim=-1).item()
            confidence = probs[0][prediction].item()

            all_predictions.append(prediction)
            all_labels.append(label)
            all_probs.append(confidence)

    # Calculate metrics
    accuracy = accuracy_score(all_labels, all_predictions)
    macro_f1 = f1_score(all_labels, all_predictions, average='macro')

    print("\n" + "=" * 60)
    print("RESULTS")
    print("=" * 60)
    print(f"\nAccuracy: {accuracy:.4f}")
    print(f"Macro F1: {macro_f1:.4f}")

    # Check if meets requirements
    if macro_f1 >= 0.70:
        print(f"\n✅ SUCCESS! Macro F1 ({macro_f1:.4f}) meets requirement (≥ 0.70)")
    else:
        print(f"\n WARNING: Macro F1 ({macro_f1:.4f}) below requirement (≥ 0.70)")
        print("   Consider: More training data, longer training, or data augmentation")

    # Get intent names
    id_to_intent = get_id_to_intent_mapping()
    intent_names = [id_to_intent[i] for i in range(len(id_to_intent))]

    # Print classification report
    print("\n" + "=" * 60)
    print("CLASSIFICATION REPORT")
    print("=" * 60 + "\n")

    report = classification_report(
        all_labels,
        all_predictions,
        target_names=intent_names,
        digits=3,
        zero_division=0
    )
    print(report)

    # Create confusion matrix
    print("\nGenerating confusion matrix...")
    cm = confusion_matrix(all_labels, all_predictions)

    # Plot confusion matrix
    plt.figure(figsize=(16, 14))
    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=intent_names,
        yticklabels=intent_names,
        cbar_kws={'label': 'Count'}
    )
    plt.title('Confusion Matrix - Intent Classification', fontsize=16, pad=20)
    plt.ylabel('True Intent', fontsize=12)
    plt.xlabel('Predicted Intent', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()

    # Save confusion matrix
    output_dir = Path('models/evaluation')
    output_dir.mkdir(parents=True, exist_ok=True)

    cm_path = output_dir / 'confusion_matrix.png'
    plt.savefig(cm_path, dpi=300, bbox_inches='tight')
    print(f"Saved confusion matrix to: {cm_path}")

    # Save detailed results
    results = {
        'accuracy': float(accuracy),
        'macro_f1': float(macro_f1),
        'average_confidence': float(np.mean(all_probs)),
        'classification_report': report,
        'per_intent_f1': {}
    }

    # Calculate per-intent F1
    for i, intent in enumerate(intent_names):
        intent_labels = [1 if l == i else 0 for l in all_labels]
        intent_preds = [1 if p == i else 0 for p in all_predictions]
        intent_f1 = f1_score(intent_labels, intent_preds, zero_division=0)
        results['per_intent_f1'][intent] = float(intent_f1)

    # Save results JSON
    results_path = output_dir / 'evaluation_results.json'
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"Saved detailed results to: {results_path}")

    print("\n" + "=" * 60)
    print("EVALUATION COMPLETE!")
    print("=" * 60)
    print("\nGenerated files:")
    print(f"  - {cm_path}")
    print(f"  - {results_path}")
    print("\nNext step:")
    print("  Run API: uvicorn api.main:app --reload")


if __name__ == "__main__":
    evaluate_model()