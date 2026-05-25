"""
app.py — Flask API สำหรับ Thai Emotion Classifier
วางไฟล์นี้ในโฟลเดอร์เดียวกับ emotion_prediction.py และ model files
รัน: python app.py
"""

import os
import re
import json
import torch
import sentencepiece as spm
from flask import Flask, request, jsonify
from flask_cors import CORS
from transformers import AutoModelForSequenceClassification

# ─────────────────────────────────────────────────────────────────────────────
# Predictor Class (เหมือน emotion_prediction.py แต่ built-in ใน API)
# ─────────────────────────────────────────────────────────────────────────────

class EmotionPredictor:
    def __init__(self, model_dir: str):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        label_map_path = os.path.join(model_dir, 'label_map.json')
        if os.path.exists(label_map_path):
            with open(label_map_path, encoding='utf-8') as f:
                meta = json.load(f)
            self.id2label = {int(k): v for k, v in meta['id2label'].items()}
        else:
            self.id2label = {0: 'anger', 1: 'fear', 2: 'joy', 3: 'neutral', 4: 'sad'}

        sp_path = os.path.join(model_dir, 'sentencepiece.bpe.model')
        self.sp = spm.SentencePieceProcessor()
        self.sp.Load(sp_path)
        self.cls_id = self.sp.PieceToId('<s>')
        self.sep_id = self.sp.PieceToId('</s>')
        self.pad_id = self.sp.PieceToId('<pad>')

        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir)
        self.model.to(self.device)
        self.model.eval()
        print(f"[API] Model loaded on {self.device} | Labels: {self.id2label}")

    def _clean(self, text: str) -> str:
        text = str(text).strip()
        text = re.sub(r'https?://\S+|www\.\S+', '', text)
        text = re.sub(r'[@#]\S+', '', text)
        text = re.sub(r'<[^>]+>', '', text)
        text = re.sub(r'[^\u0E00-\u0E7Fa-zA-Z0-9\s!?,.\'"()\-]', ' ', text)
        return re.sub(r'\s+', ' ', text).strip()

    def _tokenize(self, text: str, max_length: int = 128):
        ids  = [self.cls_id] + self.sp.EncodeAsIds(text) + [self.sep_id]
        ids  = ids[:max_length - 1] + [self.sep_id] if len(ids) > max_length else ids
        mask = [1] * len(ids)
        pad  = max_length - len(ids)
        return ids + [self.pad_id] * pad, mask + [0] * pad

    def predict(self, text: str):
        ids, mask = self._tokenize(self._clean(text))
        input_ids = torch.tensor([ids],  dtype=torch.long).to(self.device)
        attn_mask = torch.tensor([mask], dtype=torch.long).to(self.device)
        with torch.no_grad():
            logits = self.model(input_ids=input_ids, attention_mask=attn_mask).logits
            probs  = torch.softmax(logits, dim=-1).cpu().numpy()[0]
        pred_id = int(probs.argmax())
        return {
            'emotion':    self.id2label[pred_id],
            'confidence': round(float(probs[pred_id]), 4),
            'scores':     {self.id2label[i]: round(float(p), 4) for i, p in enumerate(probs)},
        }


# ─────────────────────────────────────────────────────────────────────────────
# Flask App
# ─────────────────────────────────────────────────────────────────────────────

app = Flask(__name__)
CORS(app)  # อนุญาตให้ HTML file เรียก API ได้

MODEL_DIR = '.'  # โฟลเดอร์ที่มี model files อยู่
predictor = EmotionPredictor(MODEL_DIR)


@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    if not data or 'text' not in data or not data['text'].strip():
        return jsonify({'error': 'กรุณาส่ง text มาด้วย'}), 400
    result = predictor.predict(data['text'])
    return jsonify(result)


@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'ok', 'device': str(predictor.device)})


if __name__ == '__main__':
    print("[API] Starting server at http://localhost:5000")
    app.run(host='0.0.0.0', port=5000, debug=False)