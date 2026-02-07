import os
import cv2
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import mediapipe as mp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from torchvision import transforms
from torch.utils.data import Dataset, DataLoader
from PIL import Image

'''
IN THIS APPROACH I DID PREPROCESSING USING MEDIAPIPE TO EXTRACT LANDMARKS AND WILL USE SAME PREPROCESSING BEFORE INFERENCE, I USED THIS SAME APPROACH IN BRAINWAVE AND IT GAVE DECENT RESULTS , STILL NOWHERE CLOSE TO MEDIAPIPE OBVIOUSLY AS THATS JUST LOGIC UPON LANDMARKS AND I DONT HAVE HUMOUNGOUS DATSETS
'''

DATASET_DIR = "dataset"
IMG_SIZE = 128
BATCH_SIZE = 32
EPOCHS = 100
LR = 1e-3
SAVE_EVERY = 25

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
torch.backends.cudnn.benchmark = True

CHECKPOINT_DIR = "checkpoints_mp"
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
mp_style = mp.solutions.drawing_styles

hands = mp_hands.Hands(
    static_image_mode=True,
    max_num_hands=1,
    min_detection_confidence=0.5
)

train_transform = transforms.Compose([
    transforms.RandomRotation(15),
    transforms.RandomAffine(0, translate=(0.05, 0.05)),
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5])
])

class HandLandmarkDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.samples = []
        self.class_names = sorted(os.listdir(root_dir))
        self.class_to_idx = {cls: i for i, cls in enumerate(self.class_names)}
        self.transform = transform

        for cls in self.class_names:
            cls_dir = os.path.join(root_dir, cls)
            for img in os.listdir(cls_dir):
                self.samples.append(
                    (os.path.join(cls_dir, img), self.class_to_idx[cls])
                )

    def __len__(self):
        return len(self.samples)

    def draw_landmarks(self, image):
        """
        Convert image to black canvas with only hand landmarks
        """
        h, w, _ = image.shape
        black = np.zeros((h, w, 3), dtype=np.uint8)

        results = hands.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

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

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]

        image = cv2.imread(img_path)
        image = cv2.resize(image, (IMG_SIZE, IMG_SIZE))

        landmark_img = self.draw_landmarks(image)
        landmark_img = cv2.cvtColor(landmark_img, cv2.COLOR_BGR2RGB)
        landmark_img = Image.fromarray(landmark_img)

        if self.transform:
            landmark_img = self.transform(landmark_img)

        return landmark_img, label

dataset = HandLandmarkDataset(DATASET_DIR, transform=train_transform)
loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    pin_memory=True
)

num_classes = len(dataset.class_names)
print("Classes:", dataset.class_names)
print("Total samples:", len(dataset))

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

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LR)

loss_history = []
acc_history = []

for epoch in range(1, EPOCHS + 1):
    model.train()
    running_loss = 0
    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(DEVICE, non_blocking=True)
        labels = labels.to(DEVICE, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    epoch_loss = running_loss / len(loader)
    epoch_acc = correct / total

    loss_history.append(epoch_loss)
    acc_history.append(epoch_acc)

    print(
        f"Epoch [{epoch}/{EPOCHS}] "
        f"Loss: {epoch_loss:.4f} | Acc: {epoch_acc:.3f}"
    )

    if epoch % SAVE_EVERY == 0:
        path = os.path.join(
            CHECKPOINT_DIR,
            f"gesture_mp_epoch_{epoch}.pth"
        )
        torch.save(model.state_dict(), path)
        print(f"Saved checkpoint: {path}")

torch.save(model.state_dict(), "gesture_mp_final.pth")
print("\nTraining complete. Final model saved.")

plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(loss_history, label="Loss")
plt.legend()
plt.title("Training Loss")

plt.subplot(1, 2, 2)
plt.plot(acc_history, label="Accuracy")
plt.legend()
plt.title("Training Accuracy")

plt.savefig("training_curve.png")
plt.close()
