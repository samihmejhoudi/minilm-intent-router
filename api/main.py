"""
FastAPI service for intent classification - MATCHES EVALUATION LOADING
"""
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List
import torch
from pathlib import Path
from transformers import AutoTokenizer, BertConfig, BertForSequenceClassification
import yaml
import json

# Initialize FastAPI app
app = FastAPI(
    title="Intent Router API",
    description="MiniLM-based intent classification for voice commands",
    version="1.0.0"
)

# Global variables
model = None
tokenizer = None
config = None
id_to_intent = None
device = None


class PredictionRequest(BaseModel):
    text: str

    class Config:
        json_schema_extra = {"example": {"text": "turn on the lights"}}


class IntentPrediction(BaseModel):
    intent: str
    probability: float


class PredictionResponse(BaseModel):
    intent: str
    confidence: float
    rejected: bool
    topk: List[IntentPrediction]


def load_config():
    with open('config.yaml', 'r') as f:
        return yaml.safe_load(f)


def load_intent_mapping():
    with open('data/processed/intent_mapping.json', 'r') as f:
        intent_to_id = json.load(f)
    return {v: k for k, v in intent_to_id.items()}


@app.on_event("startup")
async def startup_event():
    global model, tokenizer, config, id_to_intent, device

    print("\n" + "=" * 60)
    print("LOADING INTENT ROUTER MODEL (MATCHING EVALUATION)")
    print("=" * 60)

    # Load config
    config = load_config()
    id_to_intent = load_intent_mapping()

    # Setup paths
    model_path = Path('models/final_model')
    local_base_path = Path('models/minilm-base')

    if not model_path.exists():
        raise RuntimeError("Model not found! Run: python src/train.py")

    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nDevice: {device}")

    # 1. Load tokenizer
    print(f"Loading tokenizer from: {model_path}")
    tokenizer = AutoTokenizer.from_pretrained(str(model_path))

    # 2. Load model config from local base
    print(f"Loading model config from: {local_base_path}")
    base_config = BertConfig.from_pretrained(str(local_base_path))
    base_config.num_labels = config['model']['num_labels']

    print(f"Model architecture: {base_config.hidden_size} hidden size, {base_config.num_hidden_layers} layers")
    print(f"Number of labels: {base_config.num_labels}")

    # 3. Load trained model
    print(f"\nLoading trained model from: {model_path}")
    model = BertForSequenceClassification.from_pretrained(
        str(model_path),
        config=base_config,
        local_files_only=True
    )

    model.to(device)
    model.eval()

    print("\n" + "=" * 60)
    print("✅ MODEL LOADED SUCCESSFULLY")
    print("=" * 60)
    print(f"Ready to classify {len(id_to_intent)} intents\n")


@app.get("/")
async def root():
    return {
        "message": "Intent Router API",
        "status": "running",
        "model": "sentence-transformers/all-MiniLM-L6-v2",
        "num_intents": len(id_to_intent) if id_to_intent else 0
    }


@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "tokenizer_loaded": tokenizer is not None,
        "device": str(device) if device else "unknown"
    }


@app.get("/intents")
async def get_intents():
    if id_to_intent is None:
        raise HTTPException(status_code=500, detail="Intent mapping not loaded")

    intents = [id_to_intent[i] for i in sorted(id_to_intent.keys())]
    return {"intents": intents, "count": len(intents)}


@app.post("/predict", response_model=PredictionResponse)
async def predict_intent(request: PredictionRequest):
    if model is None or tokenizer is None:
        raise HTTPException(status_code=500, detail="Model not loaded")

    try:
        text = request.text.strip()
        if not text:
            raise HTTPException(status_code=400, detail="Text cannot be empty")

        # Tokenize
        inputs = tokenizer(
            text,
            max_length=config['model']['max_length'],
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )

        input_ids = inputs['input_ids'].to(device)
        attention_mask = inputs['attention_mask'].to(device)

        # Predict
        with torch.no_grad():
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits
            probs = torch.softmax(logits, dim=-1)

        # Get top-k
        top_k = config['inference']['top_k']
        topk_probs, topk_indices = torch.topk(probs[0], k=top_k)

        topk_predictions = [
            IntentPrediction(
                intent=id_to_intent[idx.item()],
                probability=float(prob)
            )
            for prob, idx in zip(topk_probs, topk_indices)
        ]

        # Top-1 and Top-2
        top1 = topk_predictions[0]
        top2 = topk_predictions[1] if len(topk_predictions) > 1 else None

        top_confidence = top1.probability
        margin = top1.probability - (top2.probability if top2 else 0.0)

        # Decision logic (SYSTEM CONTROL LOGIC)
        confidence_threshold = config['inference']['confidence_threshold']
        margin_threshold = 0.08

        rejected = (top_confidence < confidence_threshold) and (margin < margin_threshold)

        return PredictionResponse(
            intent=top1.intent,
            confidence=top_confidence,
            rejected=rejected,
            topk=topk_predictions
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
