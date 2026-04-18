"""
 script to explore generated data
"""
import json
from collections import Counter


def explore_data():
    # Load train data
    with open('data/processed/train.json', 'r') as f:
        train_data = json.load(f)

    print("=== Training Data Overview ===\n")
    print(f"Total samples: {len(train_data)}")

    # Count samples per intent
    intent_counts = Counter([sample['intent'] for sample in train_data])

    print("\nSamples per intent:")
    for intent, count in sorted(intent_counts.items()):
        print(f"  {intent}: {count}")

    # Show examples
    print("\n=== Sample Examples ===\n")
    for intent in list(intent_counts.keys())[:5]:  # First 5 intents
        examples = [s['text'] for s in train_data if s['intent'] == intent][:3]
        print(f"{intent}:")
        for ex in examples:
            print(f"  - {ex}")
        print()


if __name__ == "__main__":
    explore_data()