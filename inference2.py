import os
import cv2
import torch
import torch.nn as nn
import numpy as np
import mediapipe as mp
from collections import deque

from torchvision import transforms
from PIL import Image

MODEL_PATH = "gesture_mp_epoch_50.pth"
DATASET_DIR = "dataset"
IMG_SIZE = 128

STABLE_FRAMES = 10   

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class_names = sorted(os.listdir(DATASET_DIR))
num_classes = len(class_names)

print("Classes:", class_names)
print("Using device:", DEVICE)


mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
mp_style = mp.solutions.drawing_styles

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

class GestureCNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * (IMG_SIZE // 8) * (IMG_SIZE // 8), 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        return self.classifier(self.features(x))

model = GestureCNN(num_classes).to(DEVICE)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.eval()

print("Model loaded:", MODEL_PATH)

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5])
])

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("Cannot open webcam")

def draw_landmarks(frame):
    h, w, _ = frame.shape
    black = np.zeros((h, w, 3), dtype=np.uint8)

    results = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

    if not results.multi_hand_landmarks:
        return black

    for hand_landmarks in results.multi_hand_landmarks:
        mp_draw.draw_landmarks(
            black,
            hand_landmarks,
            mp_hands.HAND_CONNECTIONS,
            mp_style.get_default_hand_landmarks_style(),
            mp_style.get_default_hand_connections_style()
        )

    return black

prediction_buffer = deque(maxlen=STABLE_FRAMES)
stable_label = "None"

with torch.no_grad():
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)

        landmark_img = draw_landmarks(frame)
        landmark_img = cv2.resize(landmark_img, (IMG_SIZE, IMG_SIZE))
        landmark_img = cv2.cvtColor(landmark_img, cv2.COLOR_BGR2RGB)
        landmark_img = Image.fromarray(landmark_img)

        input_tensor = transform(landmark_img).unsqueeze(0).to(DEVICE)

        outputs = model(input_tensor)
        probs = torch.softmax(outputs, dim=1)
        conf, pred = torch.max(probs, 1)

        label = class_names[pred.item()]
        confidence = conf.item() * 100

        prediction_buffer.append(label)

        if prediction_buffer.count(label) == STABLE_FRAMES:
            stable_label = label

        cv2.putText(
            frame,
            f"Gesture: {stable_label}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.1,
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f"Confidence: {confidence:.1f}%",
            (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2
        )

        cv2.imshow("MediaPipe Landmark CNN Inference (Stable)", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

cap.release()
cv2.destroyAllWindows()
