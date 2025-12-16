# backend/inference/letter_classifier.py

import os
import torch
import cv2
import mediapipe as mp
import numpy as np
import torch.nn as nn

# ---------------- MLP (copied from training) ----------------
class MLP(nn.Module):
    def __init__(self, input_dim=63, num_classes=26):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        return self.net(x)

# ---------------- Path handling ----------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "letter", "asl_mlp.pt")

class LetterClassifier:
    def __init__(self):
        checkpoint = torch.load(
    MODEL_PATH,
    map_location="cpu",
    weights_only=False   # 🔥 IMPORTANT
)


        self.model = MLP()
        self.model.load_state_dict(checkpoint["model_state"])
        self.encoder = checkpoint["encoder"]
        self.model.eval()

        self.hands = mp.solutions.hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

    def extract_features(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = self.hands.process(rgb)

        if not result.multi_hand_landmarks:
            return None

        points = []
        for lm in result.multi_hand_landmarks[0].landmark:
            points.extend([lm.x, lm.y, lm.z])

        return np.array(points, dtype=np.float32)

    def predict(self, frame):
        features = self.extract_features(frame)
        if features is None:
            return None, 0.0

        X = torch.tensor([features], dtype=torch.float32)

        with torch.no_grad():
            logits = self.model(X)
            probs = torch.softmax(logits, dim=1)
            conf, idx = torch.max(probs, dim=1)

        letter = self.encoder.inverse_transform([idx.item()])[0]
        return letter, conf.item()
