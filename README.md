# MiniLM Intent Router

A high-performance intent classification system for voice commands, achieving **95.05% Macro F1** score.

---

## 📋 Project Overview

This project classifies user utterances into 22 predefined intents for smart home and device control.

**Performance:**
- ✅ Macro F1: **0.9505** (requirement: ≥0.70)
- ✅ Accuracy: **96.67%**
- ✅ 20/22 intents achieve perfect 100% F1 score

---

## 🚀 Setup
> ⚠️ **Note:** Model files are not included in this repo (too large for GitHub).
> You must run the training steps below to generate them before using the API.
### 1. Install Dependencies
```bash
# Create and activate virtual environment
python -m venv venv

# Windows:
venv\Scripts\activate

# Mac/Linux:
source venv/bin/activate

# Install packages
pip install -r requirements.txt
```

---

## 🔧 How to Run

### Step 1: Generate Training Data
```bash
python src/data_generation.py
```

**What this does:**
- Generates 2,200 training samples (100 per intent)
- Creates train/validation/test splits
- Saves data to `data/processed/`

---

### Step 2: Train the Model
```bash
python src/train.py
```

**What this does:**
- Trains MiniLM model for 10 epochs
- Takes ~15-20 minutes on CPU
- Saves model to `models/final_model/`

---

### Step 3: Evaluate the Model
```bash
python src/evaluate.py
```

**What this does:**
- Tests model on held-out test set
- Shows Macro F1, accuracy, and per-intent metrics
- Generates confusion matrix → `models/evaluation/confusion_matrix.png`
- Saves results → `models/evaluation/evaluation_results.json`

**Expected output:**
```
Accuracy: 0.9667
Macro F1: 0.9505
✅ SUCCESS! Macro F1 (0.9505) meets requirement (≥ 0.70)
```

---

### Step 4: Start the API Service
```bash
uvicorn api.main:app --reload
```

**What this does:**
- Starts FastAPI server on `http://localhost:8000`
- Loads the trained model
- Exposes prediction endpoints

---

### Step 5: Test the API

**Option 1: Interactive Documentation (Browser)**

Open your browser and go to:
```
http://localhost:8000/docs
```

Then:
1. Click on **POST /predict** (green button)
2. Click **"Try it out"**
3. Enter test data:
```json
   {
     "text": "turn on the lights"
   }
```
4. Click **"Execute"**
5. See the prediction results below

**Option 2: Using curl (Command Line)**
```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d "{\"text\": \"play some music\"}"
```

**Option 3: Run Test Script**
```bash
python test_api.py
```

---

## 📊 API Response Format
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

**Fields:**
- `intent`: Predicted intent name
- `confidence`: Confidence score (0-1)
- `rejected`: True if confidence below threshold (0.5)
- `topk`: Top-3 predictions with probabilities

---

## 🎯 Supported Intents (22 total)

- System: `emergency_stop`, `sleep`, `wake`, `reboot`, `query_battery`, `set_silent_mode`
- Audio: `increase_volume`, `decrease_volume`, `mute`, `play_music`, `stop_music`, `play_previous`, `play_next`
- Lights: `control_light_on`, `control_light_off`, `set_brightness`, `set_color_temp`
- Time: `set_alarm`, `cancel_alarm`, `set_reminder`
- Climate: `set_ac_temp`
- Fallback: `unknown`

---

## 📁 Project Structure
```
minilm-intent-router/
├── src/
│   ├── data_generation.py  # Step 1: Generate data
│   ├── train.py            # Step 2: Train model
│   ├── evaluate.py         # Step 3: Evaluate model
│   └── dataset.py
├── api/
│   └── main.py             # Step 4: API service
├── models/
│   ├── final_model/        # Trained model
│   └── evaluation/         # Results & confusion matrix
├── data/
│   └── processed/          # Training data
├── config.yaml             # Configuration
├── requirements.txt
└── README.md
```

---

## ⚙️ Configuration

Edit `config.yaml` to change settings:
```yaml
training:
  num_epochs: 10           # Number of training epochs
  batch_size: 32           # Batch size
  learning_rate: 0.00002   # Learning rate

inference:
  confidence_threshold: 0.5  # Reject below this confidence
  top_k: 3                   # Return top-3 predictions
```

---

## 📈 Results Summary

**Test Set Performance:**
- Accuracy: 96.67%
- Macro F1: 0.9505 (requirement: ≥0.70) ✅
- 20 out of 22 intents: 100% F1 score

**Confusion Matrix:**
Available at `models/evaluation/confusion_matrix.png`

---

## 🔍 Quick Command Reference
```bash
# Full pipeline (run in order):
python src/data_generation.py    # Generate data
python src/train.py               # Train model (~20 min)
python src/evaluate.py            # Evaluate model
uvicorn api.main:app --reload     # Start API

# Then open browser:
http://localhost:8000/docs        # Interactive API testing
```

---

## 📝 Requirements

- Python 3.8+
- 4GB RAM minimum
- CPU compatible (GPU optional)
- Dependencies in `requirements.txt`

---

## 🎓 Notes

- Training takes ~15-20 minutes on CPU, ~3-5 minutes on GPU
- Model is small and efficient (~22M parameters)
- API uses conservative confidence thresholding for production safety
- Evaluation metrics are what matter for assessment