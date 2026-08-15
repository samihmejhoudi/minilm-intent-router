# MiniLM Intent Router

Intent classification for smart home voice commands. Takes text like "turn on the lights" and routes it to one of 22 predefined intents, using a fine-tuned `sentence-transformers/all-MiniLM-L6-v2`.

Current results: 96.67% accuracy, 0.9505 Macro F1 on the held-out test set (requirement was 0.70). 20 of 22 intents hit 100% F1 — the two that don't are `increase_volume` and `decrease_volume`, covered below.

---

## Architecture

![Architecture](docs/architecture.png)

Training is a one-time offline step: `data_generation.py` builds a synthetic dataset from hand-written templates for each intent, `train.py` fine-tunes MiniLM on it, and `evaluate.py` checks the result against the test set and writes out the confusion matrix. The resulting model is saved to `models/final_model/`.

At inference time, `api/main.py` loads that model once when the FastAPI server starts. Each request to `/predict` runs a single forward pass: text goes through the tokenizer, then the 6-layer MiniLM encoder produces a 384-dim sentence embedding, a linear classification head turns that into 22 logits, and softmax converts those into probabilities. The response includes the predicted intent, its confidence, and the top-3 candidates.

---

## Setup

Model files aren't included in this repo — they're too large for GitHub. You need to run the training steps below before the API will work.

```bash
python -m venv venv

# Windows
venv\Scripts\activate
# Mac/Linux
source venv/bin/activate

pip install -r requirements.txt
```

---

## Running it

**1. Generate training data**
```bash
python src/data_generation.py
```
Builds 2,200 samples (100 per intent) from the templates in `src/intent_templates.py`, splits them 70/15/15, and saves everything to `data/processed/`.

**2. Train the model**
```bash
python src/train.py
```
Fine-tunes MiniLM for 10 epochs. About 15-20 minutes on CPU. Saves to `models/final_model/`.

**3. Evaluate**
```bash
python src/evaluate.py
```
Runs the trained model against the test set and prints accuracy, Macro F1, and per-intent metrics. Also writes the confusion matrix to `models/evaluation/confusion_matrix.png`.

Expected output:
```
Accuracy: 0.9667
Macro F1: 0.9505
SUCCESS! Macro F1 (0.9505) meets requirement (>= 0.70)
```

**4. Start the API**
```bash
uvicorn api.main:app --reload
```
Runs on `http://localhost:8000` and loads the trained model at startup.

**5. Test it**

Interactive docs at `http://localhost:8000/docs` — open `POST /predict`, click "Try it out", and send something like `{"text": "turn on the lights"}`.

Or from the command line:
```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d "{\"text\": \"play some music\"}"
```

Or just run `python test_api.py`.

---

## API response format

```json
{
  "intent": "control_light_on",
  "confidence": 0.94,
  "rejected": false,
  "topk": [
    {"intent": "control_light_on", "probability": 0.94},
    {"intent": "control_light_off", "probability": 0.04},
    {"intent": "set_brightness", "probability": 0.01}
  ]
}
```

`confidence` is the model's probability for the top intent. `rejected` is true if that confidence falls below the threshold in `config.yaml` (default 0.5). `topk` gives the top-3 predictions so a caller can build fallback logic on top if needed.

---

## Supported intents (22 total)

- System: `emergency_stop`, `sleep`, `wake`, `reboot`, `query_battery`, `set_silent_mode`
- Audio: `increase_volume`, `decrease_volume`, `mute`, `play_music`, `stop_music`, `play_previous`, `play_next`
- Lights: `control_light_on`, `control_light_off`, `set_brightness`, `set_color_temp`
- Time: `set_alarm`, `cancel_alarm`, `set_reminder`
- Climate: `set_ac_temp`
- Fallback: `unknown`

---

## Project structure

```
minilm-intent-router/
├── src/
│   ├── data_generation.py
│   ├── train.py
│   ├── evaluate.py
│   ├── intent_templates.py
│   └── dataset.py
├── api/
│   └── main.py
├── models/
│   ├── final_model/        # trained model (not in repo)
│   └── evaluation/         # metrics + confusion matrix (not in repo)
├── data/
│   └── processed/          # generated training data
├── docs/
│   ├── architecture.png
│   └── confusion_matrix.png
├── config.yaml
├── requirements.txt
└── README.md
```

---

## Configuration

`config.yaml` controls training and inference:

```yaml
training:
  num_epochs: 10
  batch_size: 32
  learning_rate: 0.00002

inference:
  confidence_threshold: 0.5
  top_k: 3
```

---

## Results

Test set: 96.67% accuracy, 0.9505 Macro F1, 0.9758 macro precision, 0.9618 macro recall.

![Confusion Matrix](docs/confusion_matrix.png)

Every intent lands cleanly on the diagonal except one pair: `increase_volume` and `decrease_volume`. The confusion isn't symmetric — most `increase_volume` test examples get predicted as `decrease_volume`, but almost none go the other way. Looking at `intent_templates.py`, the two intents are built from nearly mirrored phrase lists ("turn it up" / "turn it down", "louder" / "quieter", "raise volume" / "lower volume"), wrapped in the same shared prefixes and suffixes. The only thing distinguishing the two classes in training is a single word, which isn't enough signal for the model to lock onto reliably. Everything else in the intent set is unaffected.

Regenerating `models/evaluation/confusion_matrix.png` after any retraining will produce an updated version of this image.

---

## Confidence values

Individual predictions typically land around 20-40% confidence rather than 90%+. This is expected, not a bug — softmax spreads probability across all 22 classes, so with more classes each individual probability is naturally lower. What matters is that the top-ranked prediction is correct, which the 96.67% test accuracy confirms it usually is.

---

## Notes

- Training takes about 15-20 minutes on CPU, 3-5 minutes on GPU.
- Model is ~22M parameters, CPU-compatible.
- Python 3.8+, 4GB RAM minimum.