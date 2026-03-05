import os
import cv2
import torch
import random
import numpy as np
import matplotlib.pyplot as plt

from torch import nn, optim
from torch.utils.data import Dataset, DataLoader
from torchvision.models.video import r3d_18, R3D_18_Weights
from tqdm import tqdm
from multiprocessing import freeze_support

# ================================
# CUDA SETUP
# ================================

torch.backends.cudnn.benchmark = True
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ================================
# CONFIG
# ================================

ROOT = r"D:\AI\datasets\human_activity"
NUM_FRAMES = 16
IMG_SIZE = 112
BATCH_SIZE = 4
EPOCHS = 20
LR = 1e-4

# ================================
# DATASET
# ================================

class VideoDataset(Dataset):
    def __init__(self, root, split="train"):
        self.samples = []
        self.class_to_idx = {}

        classes = sorted(os.listdir(os.path.join(root, split)))

        for idx, c in enumerate(classes):
            self.class_to_idx[c] = idx
            class_dir = os.path.join(root, split, c)

            for f in os.listdir(class_dir):
                if f.endswith(".mp4") or f.endswith(".avi"):
                    self.samples.append((os.path.join(class_dir, f), idx))

        # Normalize for pretrained R3D
        self.mean = torch.tensor([0.43216, 0.394666, 0.37645]).view(3,1,1,1)
        self.std  = torch.tensor([0.22803, 0.22145, 0.216989]).view(3,1,1,1)

    def __len__(self):
        return len(self.samples)

    def load_clip(self, path):
        cap = cv2.VideoCapture(path)
        frames = []

        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        start = 0 if total <= NUM_FRAMES else random.randint(0, total - NUM_FRAMES)

        cap.set(cv2.CAP_PROP_POS_FRAMES, start)

        for _ in range(NUM_FRAMES):
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame)

        cap.release()

        while len(frames) < NUM_FRAMES:
            frames.append(frames[-1])

        frames = np.stack(frames)
        return frames

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        clip = self.load_clip(path)

        clip = torch.from_numpy(clip).permute(3,0,1,2).float() / 255.0
        clip = (clip - self.mean) / self.std

        return clip, label


# ================================
# TRAIN
# ================================

def main():

    train_ds = VideoDataset(ROOT, "train")
    val_ds = VideoDataset(ROOT, "val")

    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=2,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=2,
        pin_memory=True
    )

    NUM_CLASSES = len(train_ds.class_to_idx)
    print("Classes:", train_ds.class_to_idx)

    weights = R3D_18_Weights.DEFAULT
    model = r3d_18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
    model = model.to(DEVICE)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)
    scaler = torch.cuda.amp.GradScaler()

    best_acc = 0.0

    train_losses = []
    val_losses = []
    train_accs = []
    val_accs = []

    for epoch in range(EPOCHS):

        # ================= TRAIN =================
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        for clips, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}"):

            clips = clips.to(DEVICE, non_blocking=True)
            labels = labels.to(DEVICE, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            with torch.cuda.amp.autocast():
                outputs = model(clips)
                loss = criterion(outputs, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item()
            pred = outputs.argmax(1)
            correct += (pred == labels).sum().item()
            total += labels.size(0)

        train_acc = correct / total
        train_losses.append(total_loss)
        train_accs.append(train_acc)

        # ================= VALIDATION =================
        model.eval()
        val_loss = 0.0
        correct = 0
        total = 0

        with torch.no_grad():
            for clips, labels in val_loader:

                clips = clips.to(DEVICE, non_blocking=True)
                labels = labels.to(DEVICE, non_blocking=True)

                outputs = model(clips)
                loss = criterion(outputs, labels)

                val_loss += loss.item()
                pred = outputs.argmax(1)

                correct += (pred == labels).sum().item()
                total += labels.size(0)

        val_acc = correct / total
        val_losses.append(val_loss)
        val_accs.append(val_acc)

        print(
            f"\nEpoch {epoch+1}/{EPOCHS} | "
            f"Train Acc {train_acc:.4f} | "
            f"Val Acc {val_acc:.4f}"
        )

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), "cnn3d_best.pt")

    print("✅ Training finished — saved cnn3d_best.pt")

    # ================================
    # PLOT & SAVE FIGURE
    # ================================

    plt.figure(figsize=(12,5))

    # Accuracy
    plt.subplot(1,2,1)
    plt.plot(train_accs, label="Train Acc")
    plt.plot(val_accs, label="Val Acc")
    plt.title("Accuracy History")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()

    # Loss
    plt.subplot(1,2,2)
    plt.plot(train_losses, label="Train Loss")
    plt.plot(val_losses, label="Val Loss")
    plt.title("Loss History")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()

    plt.tight_layout()
    plt.savefig("training_curve.png", dpi=300)
    plt.show()

    print("📊 Saved training_curve.png")


# ================================
# RUN
# ================================

if __name__ == "__main__":
    freeze_support()
    main()