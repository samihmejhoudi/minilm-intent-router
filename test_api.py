"""
Test script for the API
"""
import requests
import json

# API endpoint
BASE_URL = "http://localhost:8000"

def test_api():
    """Test the intent router API"""
    
    print("=" * 60)
    print("TESTING INTENT ROUTER API")
    print("=" * 60)
    
    # Test 1: Health check
    print("\n1. Testing health endpoint...")
    response = requests.get(f"{BASE_URL}/health")
    print(f"Status: {response.status_code}")
    print(f"Response: {response.json()}")
    
    # Test 2: Get intents list
    print("\n2. Getting intents list...")
    response = requests.get(f"{BASE_URL}/intents")
    data = response.json()
    print(f"Total intents: {data['count']}")
    print(f"Intents: {', '.join(data['intents'][:5])}...")
    
    # Test 3: Predict intents
    print("\n3. Testing predictions...")
    print("=" * 60)
    
    test_cases = [
        "turn on the lights",
        "play some music",
        "set alarm for 7am",
        "what's the battery level",
        "emergency stop",
        "increase the volume",
        "what's the weather",  # Should be 'unknown'
        "reboot the system",
    ]
    
    for text in test_cases:
        print(f"\nInput: '{text}'")
        
        response = requests.post(
            f"{BASE_URL}/predict",
            json={"text": text}
        )
        
        if response.status_code == 200:
            result = response.json()
            print(f"  Intent: {result['intent']}")
            print(f"  Confidence: {result['confidence']:.4f}")
            print(f"  Rejected: {result['rejected']}")
            print(f"  Top-3:")
            for pred in result['topk']:
                print(f"    - {pred['intent']}: {pred['probability']:.4f}")
        else:
            print(f"  Error: {response.status_code}")
    
    print("\n" + "=" * 60)
    print("API TESTING COMPLETE!")
    print("=" * 60)


if __name__ == "__main__":
    test_api()