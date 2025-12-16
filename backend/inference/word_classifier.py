import os
import cv2
import mediapipe as mp
import numpy as np
from joblib import load  # ✅ correct loader for .joblib

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(
    BASE_DIR, "models", "word", "model_enhanced_compressed.joblib"
)


class WordClassifier:
    def __init__(self):
        # ✅ load sklearn bundle correctly
        bundle = load(MODEL_PATH)

        self.model = bundle["model"]
        self.scaler = bundle["scaler"]
        self.encoder = bundle["encoder"]

        self.hands = mp.solutions.hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

    def extract_features(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = self.hands.process(rgb)

        if not result.multi_hand_landmarks:
            return None

        sample_features = []

        # 🔒 LIMIT TO MAX 2 HANDS
        hands = result.multi_hand_landmarks[:2]

        for hand in hands:
            xs, ys, zs = [], [], []
            for lm in hand.landmark:
                xs.append(lm.x)
                ys.append(lm.y)
                zs.append(lm.z)

            x_min, x_max = min(xs), max(xs)
            y_min, y_max = min(ys), max(ys)
            z_min, z_max = min(zs), max(zs)

            for lm in hand.landmark:
                sample_features.extend([
                    (lm.x - x_min) / (x_max - x_min + 1e-5),
                    (lm.y - y_min) / (y_max - y_min + 1e-5),
                    (lm.z - z_min) / (z_max - z_min + 1e-5),
                ])

        # 🔒 FORCE EXACT FEATURE SIZE = 126
        if len(sample_features) > 126:
            sample_features = sample_features[:126]

        while len(sample_features) < 126:
            sample_features.append(0.0)

        return np.array(sample_features, dtype=np.float32).reshape(1, -1)

    def predict(self, frame):
        features = self.extract_features(frame)
        if features is None:
            return None, 0.0

        features = self.scaler.transform(features)
        probs = self.model.predict_proba(features)[0]

        idx = np.argmax(probs)
        conf = probs[idx]
        word = self.encoder.inverse_transform([idx])[0]

        return word, conf
