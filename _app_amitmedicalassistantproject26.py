# MAIN APP — run this second on port 5001
# PS ENV: python -m venv medenv && .\medenv\Scripts\activate
# pip install flask pymongo torch transformers scikit-learn
# Then: python _app_amitmedicalassistantproject26.py
# Run order:
#   1. Start MongoDB          (mongod)
#   2. Start scraper          (python _scrape... -> POST /scrape)
#   3. Start this app         (python _app...)
#   4. Train model once       (POST http://localhost:5001/train)
#   5. Predict                (POST http://localhost:5001/predict)

import os
import io
import datetime
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import torch
import gridfs
from pymongo import MongoClient
from transformers import (
    DistilBertTokenizer,
    DistilBertForSequenceClassification
)
from torch.utils.data import Dataset
from transformers import Trainer, TrainingArguments
from sklearn.preprocessing import LabelEncoder
from flask import Flask, request, jsonify

app = Flask(__name__)

client = MongoClient("mongodb://localhost:27017/")
db = client['MedAI']
conditions_col = db['Conditions']
fs = gridfs.GridFS(db)

tokenizer = None
model = None
model_labels = None

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {DEVICE}")


def load_model():
    global tokenizer, model, model_labels

    model_doc = db.models.find_one({"name": "distilbert_medical_v1"})
    if not model_doc:
        print("No trained model found in MongoDB. POST /train to train one.")
        return

    print("Loading model from MongoDB...")
    grid_out = fs.get(model_doc['gridfs_id'])
    buffer = io.BytesIO(grid_out.read())
    buffer.seek(0)

    model_labels = model_doc['labels']
    tokenizer = DistilBertTokenizer.from_pretrained('distilbert-base-uncased')
    loaded_model = DistilBertForSequenceClassification.from_pretrained(
        'distilbert-base-uncased',
        num_labels=len(model_labels)
    )
    loaded_model.load_state_dict(
        torch.load(buffer, map_location=DEVICE)
    )
    loaded_model.to(DEVICE)
    loaded_model.eval()

    model = loaded_model
    print(f"Model loaded. {len(model_labels)} conditions. Device: {DEVICE}")


class MedDataset(Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {k: v[idx] for k, v in self.encodings.items()}
        item['labels'] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


def train_and_save():
    global tokenizer, model, model_labels

    print("Fetching training data from MongoDB...")

    cursor = conditions_col.find(
        {"symptoms": {"$exists": True, "$ne": "Not specified", "$ne": ""}},
        {"condition": 1, "symptoms": 1}
    )
    data = list(cursor)

    if not data:
        print("No training data found. Run the scraper first (POST /scrape on port 5000).")
        return False

    texts = [item['symptoms'] for item in data]
    labels_raw = [item['condition'] for item in data]
    print(f"Training on {len(texts)} conditions...")

    le = LabelEncoder()
    encoded_labels = le.fit_transform(labels_raw)

    tok = DistilBertTokenizer.from_pretrained('distilbert-base-uncased')
    encodings = tok(
        texts,
        truncation=True,
        padding=True,
        max_length=256,
        return_tensors='pt'
    )

    dataset = MedDataset(encodings, encoded_labels)

    bert_model = DistilBertForSequenceClassification.from_pretrained(
        'distilbert-base-uncased',
        num_labels=len(le.classes_)
    )
    bert_model.to(DEVICE)

    training_args = TrainingArguments(
        output_dir='./results',
        num_train_epochs=3,
        per_device_train_batch_size=8,
        logging_dir='./logs',
        logging_steps=10,
        save_strategy="no",
        no_cuda=(DEVICE.type == 'cpu'), # explicitly tell Trainer if no GPU
        fp16=(DEVICE.type == 'cuda'),   # fp16 only on CUDA — crashes on CPU
        report_to="none"                # suppress wandb/tensorboard warnings
    )

    trainer = Trainer(
        model=bert_model,
        args=training_args,
        train_dataset=dataset
    )

    print("Training started...")
    trainer.train()
    print("Training complete.")

    buffer = io.BytesIO()
    torch.save(bert_model.state_dict(), buffer)
    buffer.seek(0)
    grid_id = fs.put(buffer.read(), filename="distilbert_model.pth")

    db.models.delete_many({"name": "distilbert_medical_v1"})
    db.models.insert_one({
        "name": "distilbert_medical_v1",
        "type": "DistilBERT",
        "gridfs_id": grid_id,
        "labels": list(le.classes_),
        "num_labels": len(le.classes_),
        "training_samples": len(texts),
        "device_used": str(DEVICE),
        "created": datetime.datetime.utcnow()
    })

    tokenizer = tok
    model_labels = list(le.classes_)
    bert_model.eval()
    model = bert_model

    print(f"Model saved to MongoDB. Labels: {len(le.classes_)}")
    return True


@app.route('/health', methods=['GET'])
def health():
    """Quick check — is the model loaded and DB connected?"""
    try:
        db_ok = client.server_info() is not None
    except Exception:
        db_ok = False
    return jsonify({
        "model_loaded": model is not None,
        "model_labels": len(model_labels) if model_labels else 0,
        "device": str(DEVICE),
        "db_connected": db_ok
    })


@app.route('/train', methods=['POST'])
def train_route():
    """
    POST /train
    Triggers model training. Only call this once after scraping.
    Returns immediately with 202 if already trained (pass ?retrain=true to force).
    """
    retrain = request.args.get('retrain', 'false').lower() == 'true'

    if model is not None and not retrain:
        return jsonify({
            "status": "Model already loaded. Pass ?retrain=true to force retrain."
        }), 200

    success = train_and_save()
    if success:
        return jsonify({
            "status": "Training complete.",
            "num_labels": len(model_labels) if model_labels else 0,
            "device": str(DEVICE)
        })
    else:
        return jsonify({
            "status": "Training failed — no data in DB. Run the scraper first."
        }), 400


@app.route('/predict', methods=['POST'])
def predict():
    """
    POST /predict
    Body: { "symptoms": "headache, fever, stiff neck", "top_n": 5 }
    Returns top N conditions sorted by probability.
    """
    if model is None or tokenizer is None:
        return jsonify({
            "error": "Model not loaded. POST /train first."
        }), 503

    user_data = request.get_json(silent=True)
    if not user_data:
        return jsonify({"error": "Request body must be JSON."}), 400

    symptoms_text = user_data.get('symptoms', '').strip()
    if not symptoms_text:
        return jsonify({"error": "No symptoms provided."}), 400

    top_n = int(user_data.get('top_n', 5))

    inputs = tokenizer(
        symptoms_text,
        return_tensors='pt',
        truncation=True,
        padding=True,
        max_length=256
    )
    
    inputs = {k: v.to(DEVICE) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.nn.functional.softmax(outputs.logits, dim=-1)[0]

    results = [
        {"condition": model_labels[i], "probability": round(probs[i].item(), 4)}
        for i in range(len(model_labels))
    ]
    results.sort(key=lambda x: x['probability'], reverse=True)
    top_results = results[:top_n]

    final_output = []
    
    for res in top_results:
        detail = conditions_col.find_one(   # query correct collection
            {"condition": res['condition']},
            {"_id": 0, "warnings": 1, "recommendations": 1, "url": 1}
        )
        if detail:
            res.update(detail)
        final_output.append(res)

    return jsonify({
        "input_symptoms": symptoms_text,
        "top_conditions": final_output
    })


if __name__ == '__main__':
    load_model()    # fast path
    # do NOT auto-train on startup — use POST /train instead
    print("\nApp running on http://localhost:5001")
    print("GET  /health  — check model + DB status")
    print("POST /train   — train the model (do once after scraping)")
    print("POST /predict — get condition predictions")
    app.run(debug=False, port=5001)
