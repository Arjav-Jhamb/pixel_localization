import torch, csv, os
import matplotlib.pyplot as plt
import numpy as np
from torch import nn
from torch.optim import Adam
from tqdm import tqdm


from src.config import NUM_EPOCHS, LEARNING_RATE, MODELS_DIR, LOGS_DIR, PLOTS_DIR
from src.data_generator import create_dataloaders
from src.model import build_model


def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, val_loader, _ = create_dataloaders()
    # ... rest of your code stays the same
def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, val_loader, _ = create_dataloaders()

    model = build_model().to(device)
    criterion = nn.MSELoss()
    optimizer = Adam(model.parameters(), lr=LEARNING_RATE)

    train_losses, val_losses = [], []
    best = float("inf")

    for epoch in range(1, NUM_EPOCHS + 1):
        model.train()
        train_loss = 0
        for imgs, targets in tqdm(train_loader):
            imgs, targets = imgs.to(device), targets.to(device)
            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * imgs.size(0)

        train_loss /= len(train_loader.dataset)
        train_losses.append(train_loss)

        model.eval()
        val_loss = 0
        with torch.no_grad():
            for imgs, targets in val_loader:
                imgs, targets = imgs.to(device), targets.to(device)
                loss = criterion(model(imgs), targets)
                val_loss += loss.item() * imgs.size(0)

        val_loss /= len(val_loader.dataset)
        val_losses.append(val_loss)

        print(f"Epoch {epoch} | Train: {train_loss:.4f} | Val: {val_loss:.4f}")

        if val_loss < best:
            best = val_loss
            torch.save(model.state_dict(), os.path.join(MODELS_DIR, "pixel_cnn.pt"))
            print(">> Saved best model")

    plt.plot(train_losses, label="train")
    plt.plot(val_losses, label="val")
    plt.legend()
    plt.savefig(os.path.join(PLOTS_DIR, "loss_curve.png"))
    plt.close()
