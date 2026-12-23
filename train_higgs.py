import os
import time
import urllib.request

import numpy as np
import pandas as pd
import torch
from torch.utils.data import TensorDataset, DataLoader

from model import HiggsMLP, LEARNING_RATE, NUM_EPOCHS

# =========================================================
# CONFIG
# =========================================================
HIGGS_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00280/HIGGS.csv.gz"
LOCAL_PATH = "/app/data/HIGGS.csv"
BATCH_SIZE = 1024
TRAIN_ROWS = 10_000_000
TEST_ROWS = 1_000_000


# =========================================================
# STEP 1: DOWNLOAD (excluded from benchmark timing)
# =========================================================
def download_dataset():
    os.makedirs(os.path.dirname(LOCAL_PATH), exist_ok=True)
    if os.path.exists(LOCAL_PATH):
        print(f"Dataset already present at {LOCAL_PATH}, skipping download.")
        return
    print(f"Downloading HIGGS dataset from {HIGGS_URL} ...")
    gz_path = LOCAL_PATH + ".gz"
    urllib.request.urlretrieve(HIGGS_URL, gz_path)
    print("Download complete, decompressing...")
    import gzip
    import shutil
    with gzip.open(gz_path, "rb") as f_in, open(LOCAL_PATH, "wb") as f_out:
        shutil.copyfileobj(f_in, f_out)
    os.remove(gz_path)
    print("Decompression complete.")


# =========================================================
# STEP 2: LOAD + SPLIT (timed as part of "data loading")
# =========================================================
def load_data():
    print("Loading HIGGS dataset into memory...")
    # No header in the file; column 0 is the label, columns 1-28 are features.
    df = pd.read_csv(LOCAL_PATH, header=None, dtype=np.float32)

    assert len(df) == TRAIN_ROWS + TEST_ROWS, (
        f"Expected {TRAIN_ROWS + TEST_ROWS} rows, got {len(df)}"
    )

    labels = df.iloc[:, 0].values
    features = df.iloc[:, 1:].values

    X_train = features[:TRAIN_ROWS]
    y_train = labels[:TRAIN_ROWS]
    X_test = features[TRAIN_ROWS:]
    y_test = labels[TRAIN_ROWS:]

    return X_train, y_train, X_test, y_test


def make_loaders(X_train, y_train, X_test, y_test, device):
    train_ds = TensorDataset(
        torch.from_numpy(X_train), torch.from_numpy(y_train).unsqueeze(1)
    )
    test_ds = TensorDataset(
        torch.from_numpy(X_test), torch.from_numpy(y_test).unsqueeze(1)
    )

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

    return train_loader, test_loader


# =========================================================
# STEP 3: TRAIN
# =========================================================
def train(model, optimizer, loss_fn, train_loader, device):
    model.train()
    for epoch in range(NUM_EPOCHS):
        epoch_loss = 0.0
        num_batches = 0
        for X_batch, y_batch in train_loader:
            X_batch = X_batch.to(device, non_blocking=True)
            y_batch = y_batch.to(device, non_blocking=True)

            optimizer.zero_grad()
            logits = model(X_batch)
            loss = loss_fn(logits, y_batch)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            num_batches += 1

        avg_loss = epoch_loss / num_batches
        print(f"Epoch {epoch + 1}/{NUM_EPOCHS} - avg loss: {avg_loss:.6f}")


# =========================================================
# STEP 4: TEST
# =========================================================
def test(model, test_loader, device):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            X_batch = X_batch.to(device, non_blocking=True)
            y_batch = y_batch.to(device, non_blocking=True)

            logits = model(X_batch)
            probs = torch.sigmoid(logits)
            preds = (probs > 0.5).float()

            correct += (preds == y_batch).sum().item()
            total += y_batch.size(0)

    accuracy = 100.0 * correct / total
    return accuracy


# =========================================================
# MAIN
# =========================================================
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # --- excluded from benchmark ---
    download_dataset()

    # --- timed pipeline starts here ---
    t0 = time.perf_counter()
    X_train, y_train, X_test, y_test = load_data()
    train_loader, test_loader = make_loaders(X_train, y_train, X_test, y_test, device)
    t1 = time.perf_counter()
    print(f"Data loading time: {t1 - t0:.2f} sec")

    from model import build_model_and_optimizer
    model, optimizer, loss_fn = build_model_and_optimizer(device)
    t2 = time.perf_counter()
    print(f"Model initialization time: {t2 - t1:.2f} sec")

    train(model, optimizer, loss_fn, train_loader, device)
    t3 = time.perf_counter()
    print(f"Training time: {t3 - t2:.2f} sec")

    accuracy = test(model, test_loader, device)
    t4 = time.perf_counter()
    print(f"Testing time: {t4 - t3:.2f} sec")

    total_time = t4 - t0
    print(f"\nTest accuracy: {accuracy:.4f}%")
    print(f"Total pipeline time (excluding download): {total_time:.2f} sec")
    print(f"Device used: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")


if __name__ == "__main__":
    main()