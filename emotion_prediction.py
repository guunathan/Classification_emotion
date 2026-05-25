import os
import re
import json
import torch
import sentencepiece as spm
from transformers import AutoModelForSequenceClassification


class EmotionPredictor:
    def __init__(self, model_dir: str):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # โหลด label map
        with open(os.path.join(model_dir, 'label_map.json'), encoding='utf-8') as f:
            meta = json.load(f)
        self.id2label = {int(k): v for k, v in meta['id2label'].items()}

        # โหลด tokenizer
        sp_path = os.path.join(model_dir, 'sentencepiece.bpe.model')
        self.sp = spm.SentencePieceProcessor()
        self.sp.Load(sp_path)

        self.cls_id = self.sp.PieceToId('<s>')
        self.sep_id = self.sp.PieceToId('</s>')
        self.pad_id = self.sp.PieceToId('<pad>')

        # โหลด model
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir)
        self.model.to(self.device)
        self.model.eval()

        print(f"Model loaded on {self.device}")
        print(f"Labels: {self.id2label}")

    def _clean(self, text: str) -> str:
        text = str(text).strip()
        text = re.sub(r'https?://\S+|www\.\S+', '', text)
        text = re.sub(r'[@#]\S+', '', text)
        text = re.sub(r'<[^>]+>', '', text)
        text = re.sub(r'[^\u0E00-\u0E7Fa-zA-Z0-9\s!?,.\'"()\-]', ' ', text)
        text = re.sub(r'\s+', ' ', text).strip()
        return text

    def _tokenize(self, text: str, max_length: int = 128):
        ids  = [self.cls_id] + self.sp.EncodeAsIds(text) + [self.sep_id]
        ids  = ids[:max_length - 1] + [self.sep_id] if len(ids) > max_length else ids
        mask = [1] * len(ids)
        pad  = max_length - len(ids)
        ids  += [self.pad_id] * pad
        mask += [0] * pad
        return ids, mask

    def predict(self, text: str):
        """รับ 1 ประโยค คืน dict ผลลัพธ์"""
        cleaned     = self._clean(text)
        ids, mask   = self._tokenize(cleaned)

        input_ids   = torch.tensor([ids],  dtype=torch.long).to(self.device)
        attn_mask   = torch.tensor([mask], dtype=torch.long).to(self.device)

        with torch.no_grad():
            logits = self.model(input_ids=input_ids, attention_mask=attn_mask).logits
            probs  = torch.softmax(logits, dim=-1).cpu().numpy()[0]

        pred_id = int(probs.argmax())
        return {
            'text':      text,
            'emotion':   self.id2label[pred_id],
            'confidence': float(probs[pred_id]),
            'scores':    {self.id2label[i]: float(p) for i, p in enumerate(probs)},
        }

    def predict_batch(self, texts: list, max_length: int = 128):
        """รับ list ของประโยค คืน list ของผลลัพธ์"""
        cleaned = [self._clean(t) for t in texts]
        all_ids, all_masks = [], []

        for text in cleaned:
            ids, mask = self._tokenize(text, max_length)
            all_ids.append(ids)
            all_masks.append(mask)

        input_ids = torch.tensor(all_ids,   dtype=torch.long).to(self.device)
        attn_mask = torch.tensor(all_masks, dtype=torch.long).to(self.device)

        with torch.no_grad():
            logits = self.model(input_ids=input_ids, attention_mask=attn_mask).logits
            probs  = torch.softmax(logits, dim=-1).cpu().numpy()

        results = []
        for original, prob_vec in zip(texts, probs):
            pred_id = int(prob_vec.argmax())
            results.append({
                'text':       original,
                'emotion':    self.id2label[pred_id],
                'confidence': float(prob_vec[pred_id]),
                'scores':     {self.id2label[i]: float(p) for i, p in enumerate(prob_vec)},
            })
        return results


# ── ทดสอบตรง ๆ ──────────────────────────────────────────────────────────────
if __name__ == '__main__':
    MODEL_DIR = '.'
    predictor = EmotionPredictor(MODEL_DIR)

    tests = [
    'ฉันมันก็เหมือนศพเดินได้เข้าไปทุกที คงอีกไม่นานหรอก',
    'ฉันมันก็เหมือนศพเดินได้เข้าไปทุกที',
    'หุบปากมึงไปแล้วส่งเงินมาอย่าให้กูมีน้ำโห',
    'ช่วยด้วยพี่ ฉันไม่อยากเข้าไปเลยฉันกลัว',
    'ไม่และเป็นฉัน ฉันจะไม่ทำอย่างนั้น',
    'ที่ต้องนั้นมันควรเป็นฉัน ไม่ใช่เขา',
    'เลิกงอแงเป็นเด็กได้แล้ว รำคาญชิบหาย',
    'นาตาชาบอกว่าคุณเก่งที่สุด มีดีอะไรละ',
    'ก็วันนี้ได้ฆ่าคนหลายๆคนในคืนเดียว ก็คงสนุกไม่น้อยใช่ไหมละ',
    'กูแค้นมึง มึงทำให้กูเป็นแบบนี้',
    'ความโกรธของฉันมันได้จางหายไปหมดแล้วตอนนี้มีแต่ความสงบ',
    'นอยวะ',
    'โกรธแย้วนะ',
    'จะว่างั้นก็ได้ แต่ไม่ค่อยรู้สึกอะไรด้วยหรอกนะ',
    'การยอมรับตุ๊กตานี่คือความผิดพลาดครั้งใหญ่ และจากนั้น วิญญาณอมนุษย์ล่อลวงคุณ คุณยอมให้มันเข้ามารังควาน',
    'กรุงลากอส ปัจจุบัน เห็นอะไรมั่ง ตำรวจท้องที่ทั่วไป โรงพักขนาดเล็ก ตำรวจ ถนนสงบ เหมาะเป็นเป้า',
    'เขาสื่อสารกับพวกสัตว์ได้ ชื่อเสียงของหมอดูลิตเติ้ลขจรไปไกล แม้แต่พระราชินีอังกฤษ ยังทรงเรียกถวายงาน',
    'นั่งข้างหลังเหงาจังเลย',
    'โอเค แต่ผมต้องเอามือจับพวงมาลัย',
    'เธอคงเป็นเมียรักคู่ชีวิตผมได้',
    'เหมือนขอทาน 2 คนชักหนอนโชว์ล่ะมั้ง โอเคพอเถอะ',
    'ฉันยกตัวอย่างได้ทั้งวัน สรุปคือมันแย่',
    'ฉันรอมา 1 ปี 3 สัปดาห์ 6 วันกับอีก...14 นาทีให้เขาแก้ไขสิ่งที่เขาทำกับฉัน เขาทำอะไรคุณเหรอ คุณพูล ทำงี้..แบร่!',
    'ผมต้องเลียไข่ใครถึงมีหนังเป็นของตัวเอง',
    'สายไปแล้ว เราจะเข้าไปแล้ว โบลตั้น แผนยกเลิกแล้ว',
    'ฉันตกอยู่ในสถานการณ์ ที่ต้องเลือกระหว่างตาย...กับมีชีวิตรอดไปหาครอบครัว',
    'ตอนคุณออกไปปฏิบัติหน้าที่ คุณรู้ว่าคุณอาจถูกยิงตายในหน้าที่ได้ แต่มันไม่ทำให้อะไรเปลี่ยนไปคุณก็ยังคงทำต่อไป',
    'ทำเป็นตื่นตูมไปได้ มาเร็วมาสนุกกัน',
    'คือมึงอยากให้กูอมจู๋ให้มันใช่ไหม'
    ]

    for sentence in tests:
        result = predictor.predict(sentence)
        print(f"[{result['emotion'].upper():>7}] ({result['confidence']:.0%})  {result['text']}")