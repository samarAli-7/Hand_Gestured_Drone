import torch
import torch.nn as nn
import cv2
import os
from torchvision import transforms
from PIL import Image
import numpy as np

MODEL_PATH = "checkpoints/gesture_cnn_epoch_100.pth"
DATASET_DIR = "dataset"
IMG_SIZE = 128
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class_names = sorted(os.listdir(DATASET_DIR))
print("Classes:", class_names)

num_classes = len(class_names)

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
        x = self.features(x)
        x = self.classifier(x)
        return x

model = GestureCNN(num_classes).to(DEVICE)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.eval()

print(f"Loaded model from {MODEL_PATH}")


transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5])
])


cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError("Cannot open webcam")

print("\nPress 'q' to quit")


with torch.no_grad():
    while True:
        ret, frame = cap.read()
        if not ret:
            break

     
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)

    
        input_tensor = transform(pil_img).unsqueeze(0).to(DEVICE)

     
        outputs = model(input_tensor)
        probs = torch.softmax(outputs, dim=1)
        conf, pred = torch.max(probs, 1)

        label = class_names[pred.item()]
        confidence = conf.item() * 100


        cv2.putText(
            frame,
            f"{label} ({confidence:.1f}%)",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            (0, 255, 0),
            2
        )

        cv2.imshow("Gesture Recognition", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break


cap.release()
cv2.destroyAllWindows()
print("Inference stopped")
