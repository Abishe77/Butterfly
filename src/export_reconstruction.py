
import json
import numpy as np
import torch

from pathlib import Path

from src.evaluate_nn import (
    load_models,
    load_test_data,
    reconstruct_batch,
    N_SENSORS,
    SEED
)

from src.nn_dataset import SparseFlowDataset


PROJECT_ROOT = Path(__file__).resolve().parent.parent

TEST_INDEX = 722
SOURCE_SNAPSHOT = 21129

GRID_SIZE = 15
GRID_SPACING = 0.001
TIME_STEP = 0.005

OUTPUT_PATH = (
    PROJECT_ROOT
    / "visualization"
    / "butterfly-visualization"
    / "data"
    / "reconstruction.json"
)


def main():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Device: {device}")

    # loading the trained neural model and POD basis
    model, velocity_mean, velocity_std, pod = load_models(device)

    print(f"POD modes: {pod.n_modes}")
    print(f"POD regularization: {pod.regularization}")

    # loading the untouched test partition
    X_test = load_test_data()

    if not 0 <= TEST_INDEX < X_test.shape[1]:
        raise IndexError("Selected test index is invalid")

    # recreating the original sensor configuration
    dataset = SparseFlowDataset(
        X_test,
        velocity_mean=velocity_mean,
        velocity_std=velocity_std,
        n_sensors=N_SENSORS,
        training=False,
        seed=SEED
    )

    sensor_input, target, sensor_indices = dataset[TEST_INDEX]

    # adding batch dimension
    sensor_input = sensor_input.unsqueeze(0)
    target = target.unsqueeze(0)
    sensor_indices = sensor_indices.unsqueeze(0)

    print(f"Test index: {TEST_INDEX}")
    print(f"Source snapshot: {SOURCE_SNAPSHOT}")
    print(f"Sensor count: {N_SENSORS}")

    # reconstructing both velocity fields
    print("\nReconstructing velocity fields...")

    original, neural_prediction, pod_prediction, indices = (
        reconstruct_batch(
            model,
            pod,
            sensor_input,
            target,
            sensor_indices,
            velocity_mean,
            velocity_std,
            device
        )
    )

    # restoring spatial dimensions
    gappy_pod = pod_prediction[0].reshape(
        GRID_SIZE, GRID_SIZE, GRID_SIZE, 3
    )

    neural = neural_prediction[0].reshape(
        GRID_SIZE, GRID_SIZE, GRID_SIZE, 3
    )

    ground_truth = original[0].reshape(
        GRID_SIZE, GRID_SIZE, GRID_SIZE, 3
    )

    # preparing the exported data
    data = {
        "grid_shape": [GRID_SIZE, GRID_SIZE, GRID_SIZE],
        "grid_spacing": GRID_SPACING,
        "time_step": TIME_STEP,

        "test_index": TEST_INDEX,
        "source_snapshot": SOURCE_SNAPSHOT,

        "sensor_count": N_SENSORS,
        "sensor_seed": SEED,
        "pod_modes": pod.n_modes,
        "pod_regularization": pod.regularization,

        "sensor_indices": indices[0].tolist(),

        "ground_truth": ground_truth.tolist(),
        "gappy_pod": gappy_pod.tolist(),
        "neural_network": neural.tolist()
    }

    # creating the output directory
    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # exporting the reconstructed fields
    with open(OUTPUT_PATH, "w") as file:
        json.dump(data, file)

    print("\nReconstruction export completed!")
    print("Grid shape:", data["grid_shape"])
    print("Gappy POD shape:", gappy_pod.shape)
    print("Neural Network shape:", neural.shape)
    print("Sensor count:", len(data["sensor_indices"]))
    print("Saved to:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
