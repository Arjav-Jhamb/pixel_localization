import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from torch import nn


from src.config import MODELS_DIR, PLOTS_DIR
from src.data_generator import create_dataloaders
from src.model import build_model

def evaluate():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, _, test_loader = create_dataloaders()

    model = build_model().to(device)
    model.load_state_dict(torch.load(os.path.join(MODELS_DIR, "pixel_cnn.pt"), map_location=device))
    model.eval()
    criterion = nn.MSELoss()

    all_preds, all_targets, test_loss = [], [], 0

    with torch.no_grad():
        for imgs, targets in test_loader:
            imgs, targets = imgs.to(device), targets.to(device)
            outputs = model(imgs)
            loss = criterion(outputs, targets)
            test_loss += loss.item() * imgs.size(0)

            all_preds.append(outputs.cpu().numpy())
            all_targets.append(targets.cpu().numpy())

    test_loss /= len(test_loader.dataset)
    print("Test MSE:", test_loss)

    preds = np.concatenate(all_preds)
    targets = np.concatenate(all_targets)

    plt.scatter(targets[:, 0], preds[:, 0], alpha=0.5, label="X")
    plt.scatter(targets[:, 1], preds[:, 1], alpha=0.5, label="Y")
    plt.plot([0, 50], [0, 50], "--")
    plt.legend()
    plt.title("True vs Predicted Coordinates")
    plt.savefig(os.path.join(PLOTS_DIR, "scatter.png"))
    plt.close()