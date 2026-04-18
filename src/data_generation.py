"""
Data generation script for intent classification
"""
import yaml
import json
import random
from pathlib import Path
from intent_templates import INTENT_TEMPLATES, PREFIXES, SUFFIXES


def load_config():
    """Load configuration from config.yaml"""
    with open('config.yaml', 'r') as f:
        return yaml.safe_load(f)


def generate_variations(template, num_variations=10):
    """Generate variations of a template with prefixes and suffixes"""
    variations = []

    for _ in range(num_variations):
        prefix = random.choice(PREFIXES)
        suffix = random.choice(SUFFIXES)

        # Combine template with prefix/suffix
        text = f"{prefix}{template}{suffix}".strip()

        # Add some character variations
        if random.random() < 0.3:  # 30% chance
            text = text.replace("please", random.choice(["please", "pls"]))

        variations.append(text)

    return variations


def generate_intent_data(intent_name, templates, samples_per_intent):
    """Generate training samples for a single intent"""
    samples = []

    # Use base templates
    for template in templates:
        samples.append({"text": template, "intent": intent_name})

    # Generate variations
    while len(samples) < samples_per_intent:
        template = random.choice(templates)
        variations = generate_variations(template, num_variations=5)

        for variation in variations:
            if len(samples) >= samples_per_intent:
                break

            # Avoid duplicates
            if variation not in [s["text"] for s in samples]:
                samples.append({"text": variation, "intent": intent_name})

    return samples[:samples_per_intent]


def split_data(data, train_split, val_split, test_split):
    """Split data into train, validation, and test sets"""
    random.shuffle(data)

    total = len(data)
    train_end = int(total * train_split)
    val_end = int(total * (train_split + val_split))

    train_data = data[:train_end]
    val_data = data[train_end:val_end]
    test_data = data[val_end:]

    return train_data, val_data, test_data


def save_data(data, filepath):
    """Save data to JSON file"""
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)

    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

    print(f"Saved {len(data)} samples to {filepath}")


def generate_training_data():
    """Generate synthetic training data for all intents"""
    config = load_config()
    intents = config['intents']
    samples_per_intent = config['data']['samples_per_intent']

    print(f"Generating data for {len(intents)} intents...")
    print(f"Target: {samples_per_intent} samples per intent\n")

    all_data = []

    # Generate data for each intent
    for intent in intents:
        if intent not in INTENT_TEMPLATES:
            print(f"  Warning: No templates for intent '{intent}'")
            continue

        templates = INTENT_TEMPLATES[intent]
        samples = generate_intent_data(intent, templates, samples_per_intent)
        all_data.extend(samples)

        print(f"✓ {intent}: {len(samples)} samples")

    print(f"\nTotal samples generated: {len(all_data)}")

    # Split into train/val/test
    train_split = config['data']['train_split']
    val_split = config['data']['val_split']
    test_split = config['data']['test_split']

    train_data, val_data, test_data = split_data(
        all_data, train_split, val_split, test_split
    )

    print(f"\nData split:")
    print(f"  Train: {len(train_data)} samples")
    print(f"  Validation: {len(val_data)} samples")
    print(f"  Test: {len(test_data)} samples")

    # Save to files
    save_data(train_data, 'data/processed/train.json')
    save_data(val_data, 'data/processed/val.json')
    save_data(test_data, 'data/processed/test.json')

    # Save intent mapping
    intent_to_id = {intent: idx for idx, intent in enumerate(intents)}
    save_data(intent_to_id, 'data/processed/intent_mapping.json')

    print("\n  Data generation complete!")
    print("\nNext steps:")
    print("  1. Review generated data in data/processed/")
    print("  2. Run: python src/train.py")


if __name__ == "__main__":
    random.seed(42)
    generate_training_data()