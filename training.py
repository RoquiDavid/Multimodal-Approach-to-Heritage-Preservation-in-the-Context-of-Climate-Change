# training.py

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from sklearn.metrics import (accuracy_score, f1_score, precision_score, recall_score)

from config import set_seed, device
from models import AdaptiveMultimodalLoss

def compute_metrics(predictions, labels):
    preds = predictions.argmax(dim=-1).cpu().numpy()
    labels = labels.cpu().numpy()
    return {
        'Accuracy': accuracy_score(labels, preds),
        'Precision': precision_score(labels, preds, average="weighted", zero_division=0),
        'Recall': recall_score(labels, preds, average="weighted", zero_division=0),
        'F1-score': f1_score(labels, preds, average="weighted", zero_division=0)
    }

#Train function
def train_tiny_model(model, train_loader, val_loader, seed, is_adaptive=False, epochs=30, target_correlation=0.5):
    set_seed(seed)
    model = model.to(device)

    if is_adaptive:
        criterion = AdaptiveMultimodalLoss(nn.CrossEntropyLoss(),
                                          lambda_initial=0.01, alpha=0.05,
                                          target_correlation=target_correlation)
    else:
        criterion = nn.CrossEntropyLoss()

    optimizer = optim.AdamW(model.parameters(), lr=5e-4, weight_decay=0.05)
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3, min_lr=1e-6)

    best_vloss = float('inf')
    best_state = None
    patience = 0
    max_patience = 5

    for ep in range(epochs):
        model.train()
        for s, i, y in train_loader:
            s, i, y = s.to(device), i.to(device), y.to(device)

            output = model(s, i)

            if isinstance(output, tuple):
                logits, zs, zi = output
                loss = criterion(logits, y, zs, zi, ep) if is_adaptive else criterion(logits, y)
            else:
                logits = output
                loss = criterion(logits, y)

            optimizer.zero_grad()
            loss.backward()
 
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            optimizer.step()

        model.eval()
        vloss = 0.0
        with torch.no_grad():
            for s, i, y in val_loader:
                s, i, y = s.to(device), i.to(device), y.to(device)

                output = model(s, i)

                if isinstance(output, tuple):
                    logits, zs, zi = output
                    vloss += (criterion(logits, y, zs, zi, ep) if is_adaptive else criterion(logits, y)).item()
                else:
                    logits = output
                    vloss += criterion(logits, y).item()

        vloss /= len(val_loader)
        scheduler.step(vloss)

        if vloss < best_vloss:
            best_vloss = vloss
            best_state = model.state_dict().copy()
            patience = 0
        else:
            patience += 1
            if patience >= max_patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    return model

#Collection predictions for visualisation and analysis
def collect_predictions(model, val_loader, test_loader):
    model.eval()
    val_logits, val_labels = [], []
    with torch.no_grad():
        for s, i, y in val_loader:
            s, i = s.to(device), i.to(device)

            output = model(s, i)
            logits = output[0] if isinstance(output, tuple) else output

            val_logits.append(logits.cpu())
            val_labels.append(y)

    test_logits, test_labels = [], []
    with torch.no_grad():
        for s, i, y in test_loader:
            s, i = s.to(device), i.to(device)

            output = model(s, i)
            logits = output[0] if isinstance(output, tuple) else output

            test_logits.append(logits.cpu())
            test_labels.append(y)

    return (torch.cat(val_logits), torch.cat(val_labels),
            torch.cat(test_logits), torch.cat(test_labels))
