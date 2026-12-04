
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import DataLoader

from src.data_loader import (
    load_dataset,
    split_dataset
)

from src.nn_dataset import (
    compute_velocity_statistics,
    SparseFlowDataset
)

from src.nn_model import ButterflyReconstructor


PROJECT_ROOT = Path(__file__).resolve().parent.parent

ARTIFACT_DIR = PROJECT_ROOT / "artifacts" / "neural"
RESULT_DIR = PROJECT_ROOT / "results" / "neural"

ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

CHECKPOINT_PATH = ARTIFACT_DIR / "best_model.pt"
HISTORY_PATH = RESULT_DIR / "training_history.json"

CASE_NAME = "Case1_Gradient"

N_SNAPSHOTS = 24000
N_SENSORS = 100

BATCH_SIZE = 4
MAX_EPOCHS = 50

LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4

SCHEDULER_PATIENCE = 3
EARLY_STOPPING_PATIENCE = 10

SEED = 42

MODEL_CONFIG = {
    "grid_size": 15,
    "embedding_dim": 128,
    "n_heads": 4,
    "feedforward_dim": 256,
    "encoder_blocks": 4,
    "decoder_blocks": 2
}


random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


def train_one_epoch(
    model,
    loader,
    optimizer,
    criterion,
    device
):

    model.train()

    total_loss = 0.0
    total_samples = 0

    for batch_index, batch in enumerate(loader):

        sensor_input, target, _ = batch

        sensor_input = sensor_input.to(
            device,
            non_blocking=True
        )

        target = target.to(
            device,
            non_blocking=True
        )

        optimizer.zero_grad(set_to_none=True)

        prediction = model(sensor_input)

        loss = criterion(prediction, target)

        loss.backward()

        optimizer.step()

        batch_size = sensor_input.shape[0]

        total_loss += loss.item() * batch_size
        total_samples += batch_size

        if (batch_index + 1) % 100 == 0:

            print(
                f"  Training batch "
                f"{batch_index + 1}/{len(loader)} "
                f"| Loss: {loss.item():.6f}"
            )

    return total_loss / total_samples


def validate(
    model,
    loader,
    criterion,
    device
):

    model.eval()

    total_loss = 0.0
    total_samples = 0

    with torch.no_grad():

        for sensor_input, target, _ in loader:

            sensor_input = sensor_input.to(
                device,
                non_blocking=True
            )

            target = target.to(
                device,
                non_blocking=True
            )

            prediction = model(sensor_input)

            loss = criterion(prediction, target)

            batch_size = sensor_input.shape[0]

            total_loss += loss.item() * batch_size
            total_samples += batch_size

    return total_loss / total_samples


def load_training_history(checkpoint):

    # Prefer history embedded in newer checkpoints.
    if "history" in checkpoint:

        history = checkpoint["history"]

    # The original Epoch 6 checkpoint has no embedded history.
    elif HISTORY_PATH.exists():

        with open(HISTORY_PATH, "r") as file:
            history = json.load(file)

    else:

        raise FileNotFoundError(
            "Training history is missing. "
            "Cannot safely resume the existing checkpoint."
        )

    required_keys = [
        "train_loss",
        "validation_loss",
        "learning_rate"
    ]

    for key in required_keys:

        if key not in history:
            raise ValueError(
                f"Training history is missing: {key}"
            )

    # Keep history only up to the checkpoint epoch.
    # This prevents later, non-best epochs from being
    # mixed with an earlier best checkpoint.
    checkpoint_epoch = checkpoint["epoch"]

    for key in required_keys:

        history[key] = history[key][:checkpoint_epoch]

        if len(history[key]) != checkpoint_epoch:

            raise ValueError(
                f"History length mismatch for {key}. "
                f"Expected {checkpoint_epoch} entries."
            )

    return history


def main():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("\nBUTTERFLY TRAINING")

    print("Device:", device)
    print("Case:", CASE_NAME)

    # Load the complete dataset.
    print("\nLoading dataset...")

    X = load_dataset(
        N_SNAPSHOTS,
        case=CASE_NAME
    )

    # Chronological split.
    print("\nSplitting dataset...")

    X_train, X_val, X_test = split_dataset(X)

    print("Train snapshots:", X_train.shape[1])
    print("Validation snapshots:", X_val.shape[1])
    print("Test snapshots:", X_test.shape[1])

    # Check for an existing checkpoint.
    checkpoint = None

    if CHECKPOINT_PATH.exists():

        print("\nExisting best checkpoint found.")

        checkpoint = torch.load(
            CHECKPOINT_PATH,
            map_location=device,
            weights_only=False
        )

        if checkpoint["model_config"] != MODEL_CONFIG:

            raise ValueError(
                "Checkpoint model configuration does not "
                "match the current MODEL_CONFIG."
            )

        print("Checkpoint epoch:", checkpoint["epoch"])
        print(
            "Checkpoint validation loss:",
            f"{checkpoint['best_val_loss']:.6f}"
        )

        # Restore the original training normalization.
        velocity_mean = np.asarray(
            checkpoint["velocity_mean"]
        )

        velocity_std = np.asarray(
            checkpoint["velocity_std"]
        )

        print("\nRestored normalization from checkpoint.")

    else:

        print("\nNo checkpoint found. Starting fresh training.")

        velocity_mean, velocity_std = (
            compute_velocity_statistics(X_train)
        )

    print("\nVelocity mean:", velocity_mean)
    print("Velocity std:", velocity_std)

    # Persist the normalization statistics.
    np.savez(
        ARTIFACT_DIR / "normalization.npz",
        velocity_mean=velocity_mean,
        velocity_std=velocity_std
    )

    # Create datasets.
    train_dataset = SparseFlowDataset(
        X_train,
        velocity_mean,
        velocity_std,
        n_sensors=N_SENSORS,
        training=True,
        seed=SEED
    )

    val_dataset = SparseFlowDataset(
        X_val,
        velocity_mean,
        velocity_std,
        n_sensors=N_SENSORS,
        training=False,
        seed=123
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=(device.type == "cuda")
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda")
    )

    # Initialize model.
    model = ButterflyReconstructor(
        **MODEL_CONFIG
    ).to(device)

    total_parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print("\nTrainable parameters:", f"{total_parameters:,}")

    criterion = nn.MSELoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=SCHEDULER_PATIENCE
    )

    # Restore previous training state.
    if checkpoint is not None:

        print("\nRestoring model weights...")

        model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        print("Restoring optimizer state...")

        optimizer.load_state_dict(
            checkpoint["optimizer_state_dict"]
        )

        # Restore scheduler state when available.
        if "scheduler_state_dict" in checkpoint:

            scheduler.load_state_dict(
                checkpoint["scheduler_state_dict"]
            )

            print("Scheduler state restored.")

        else:

            print(
                "Older checkpoint: scheduler state unavailable."
            )

            print(
                "Using a fresh scheduler with restored "
                "optimizer learning rate."
            )

        history = load_training_history(checkpoint)

        best_val_loss = checkpoint["best_val_loss"]

        # The best checkpoint is saved only when validation
        # improves, so its early-stopping counter is zero.
        epochs_without_improvement = 0

        start_epoch = checkpoint["epoch"] + 1

        print("\nCheckpoint restoration complete.")

        print("Resuming from epoch:", start_epoch)

        print(
            "Restored learning rate:",
            optimizer.param_groups[0]["lr"]
        )

    else:

        history = {
            "train_loss": [],
            "validation_loss": [],
            "learning_rate": []
        }

        best_val_loss = float("inf")
        epochs_without_improvement = 0
        start_epoch = 1

    # Save architecture configuration.
    with open(
        ARTIFACT_DIR / "model_config.json",
        "w"
    ) as file:

        json.dump(
            MODEL_CONFIG,
            file,
            indent=4
        )

    # Training loop.
    for epoch in range(start_epoch, MAX_EPOCHS + 1):

        print(f"\nEPOCH {epoch}/{MAX_EPOCHS}")

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        train_loss = train_one_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            device
        )

        val_loss = validate(
            model,
            val_loader,
            criterion,
            device
        )

        scheduler.step(val_loss)

        current_lr = optimizer.param_groups[0]["lr"]

        history["train_loss"].append(train_loss)
        history["validation_loss"].append(val_loss)
        history["learning_rate"].append(current_lr)

        print("\nEpoch results:")
        print(f"Training loss:   {train_loss:.6f}")
        print(f"Validation loss: {val_loss:.6f}")
        print(f"Learning rate:   {current_lr:.7f}")

        if device.type == "cuda":

            torch.cuda.synchronize()

            peak_memory = (
                torch.cuda.max_memory_allocated(device)
                / (1024 ** 2)
            )

            print(f"Peak GPU memory: {peak_memory:.2f} MB")

        # Save the best validation checkpoint.
        if val_loss < best_val_loss:

            best_val_loss = val_loss
            epochs_without_improvement = 0

            checkpoint = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "best_val_loss": best_val_loss,
                "model_config": MODEL_CONFIG,
                "velocity_mean": velocity_mean,
                "velocity_std": velocity_std,
                "history": history
            }

            torch.save(
                checkpoint,
                CHECKPOINT_PATH
            )

            print("\nNew best model checkpoint saved!")

        else:

            epochs_without_improvement += 1

            print(
                "No validation improvement:",
                epochs_without_improvement,
                "/",
                EARLY_STOPPING_PATIENCE
            )

        # Save history after every completed epoch.
        with open(HISTORY_PATH, "w") as file:

            json.dump(
                history,
                file,
                indent=4
            )

        # Early stopping.
        if epochs_without_improvement >= EARLY_STOPPING_PATIENCE:

            print("\nEarly stopping triggered.")
            break

    print("\nTRAINING COMPLETE ")

    print(f"Best validation loss: {best_val_loss:.6f}")

    print("Best checkpoint:", CHECKPOINT_PATH)
    print("Training history:", HISTORY_PATH)


if __name__ == "__main__":
    main()
