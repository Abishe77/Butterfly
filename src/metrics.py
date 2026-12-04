import numpy as np
import json
from pathlib import Path


# Evaluating velocity reconstruction

def evaluate(original, predicted):

    if original.shape != predicted.shape:
        raise ValueError("Shape mismatch")

    error = original - predicted

    mse = np.mean(error**2)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(error))

    original_norm = np.linalg.norm(original)

    relative_error = (
        float(np.linalg.norm(error) / original_norm * 100)
        if original_norm > 0 else None
    )

    return {
        "mse": float(mse),
        "rmse": float(rmse),
        "mae": float(mae),
        "relative_error": relative_error
    }


# Evaluating reconstruction at unobserved locations

def evaluate_unobserved(original, predicted, sensor_indices):

    sensor_indices = np.asarray(sensor_indices)

    sensor_features = (
        sensor_indices[:, None] * 3 + np.arange(3)
    ).reshape(-1)

    mask = np.ones(original.shape[0], dtype=bool)
    mask[sensor_features] = False

    if not mask.any():
        raise ValueError("No unobserved locations")

    return evaluate(original[mask], predicted[mask])


# Saving evaluation results

def save_metrics(results, path):

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", encoding="utf-8") as file:

        json.dump(
            results,
            file,
            indent=4,
            allow_nan=False
        )