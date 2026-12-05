
import numpy as np
import torch
from torch.utils.data import DataLoader
from pathlib import Path

from src.data_loader import load_dataset, split_dataset
from src.nn_dataset import SparseFlowDataset
from src.nn_model import ButterflyReconstructor
from src.pod import POD
from src.metrics import evaluate, evaluate_unobserved, save_metrics

#Configs
PROJECT_ROOT = Path(__file__).resolve().parent.parent
CASE_NAME = "Case1_Gradient"
N_SNAPSHOTS = 24000
N_SENSORS = 100
BATCH_SIZE = 4
SEED = 123

NEURAL_CHECKPOINT = (
    PROJECT_ROOT / "artifacts" / "neural" / "best_model.pt"
)

POD_ARTIFACT = (
    PROJECT_ROOT / "artifacts" / "pod_basis_200.npz"
)

RESULTS_DIR = PROJECT_ROOT / "results" / "neural"


def load_models(device):

    checkpoint = torch.load(
        NEURAL_CHECKPOINT,
        map_location=device,
        weights_only=False
    )

    # Reconstruct the architecture.
    model = ButterflyReconstructor(
        **checkpoint["model_config"]
    ).to(device)

    # Restore the trained weights.
    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    velocity_mean = checkpoint["velocity_mean"]
    velocity_std = checkpoint["velocity_std"]

    pod = POD.load(POD_ARTIFACT)

    return model, velocity_mean, velocity_std, pod


def load_test_data():
    print("\nLoading experiment dataset")

    X = load_dataset(
        n_snapshots=N_SNAPSHOTS,
        case = CASE_NAME
    )
    _,_,X_test = split_dataset(X)

    
    print(f"Test snapshots: {X_test.shape[1]}")
    print(f"Test data shape: {X_test.shape}")

    return X_test

#prepare dataset and sensor obs
def prepare_test_loader(X_test, velocity_mean, velocity_std):

    test_dataset = SparseFlowDataset(
        X_test,
        velocity_mean=velocity_mean,
        velocity_std=velocity_std,
        n_sensors=N_SENSORS,
        training=False,
        seed=SEED
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    return test_loader


# Evaluate both reconstruction methods


def reconstruct_batch(
    model,
    pod,
    sensor_input,
    target,
    sensor_indices,
    velocity_mean,
    velocity_std,
    device
):

    # Move neural inputs to the selected device
    sensor_input = sensor_input.to(device)
    target = target.to(device)

    # Neural reconstruction in normalized units
    with torch.no_grad():

        neural_prediction = model(sensor_input)

    # Convert neural output to physical velocity units
    mean = torch.as_tensor(
        velocity_mean,
        dtype=torch.float32,
        device=device
    ).view(1, 3, 1, 1, 1)

    std = torch.as_tensor(
        velocity_std,
        dtype=torch.float32,
        device=device
    ).view(1, 3, 1, 1, 1)

    neural_prediction = (
        neural_prediction * std + mean
    )

    # Convert target back to physical velocity units
    target = target * std + mean

    # Convert fields to (B, 10125)
    neural_prediction = (
        neural_prediction
        .permute(0, 2, 3, 4, 1)
        .reshape(sensor_input.shape[0], -1)
        .cpu()
        .numpy()
    )

    original = (
        target
        .permute(0, 2, 3, 4, 1)
        .reshape(sensor_input.shape[0], -1)
        .cpu()
        .numpy()
    )

    # Reconstruct each snapshot using Gappy POD
    sensor_indices = sensor_indices.numpy()

    pod_predictions = []

    for i in range(len(sensor_indices)):

        indices = sensor_indices[i]

        sensor_features = (
            indices[:, None] * 3 + np.arange(3)
        ).reshape(-1)

        measurements = original[
            i, sensor_features
        ]

        pod_prediction = pod.reconstruct_sparse(
            indices,
            measurements
        )

        pod_predictions.append(
            pod_prediction[:, 0]
        )

    pod_predictions = np.stack(
        pod_predictions,
        axis=0
    )

    return original, neural_prediction, pod_predictions, sensor_indices




# Evaluate one reconstructed snapshot


def evaluate_snapshot(original, predicted, sensor_indices):

    # Overall reconstruction metrics
    overall = evaluate(original, predicted)

    # Metrics excluding observed sensor locations
    unobserved = evaluate_unobserved(
        original,
        predicted,
        sensor_indices
    )

    # Reshape into spatial points and velocity components
    original_components = original.reshape(-1, 3)
    predicted_components = predicted.reshape(-1, 3)

    # Create a mask for locations not observed by sensors
    observed_mask = np.zeros(3375, dtype=bool)
    observed_mask[sensor_indices] = True

    unobserved_mask = ~observed_mask

    component_metrics = {}
    unobserved_component_metrics = {}

    component_names = ["u", "v", "w"]

    for component, name in enumerate(component_names):

        component_metrics[name] = evaluate(
            original_components[:, component],
            predicted_components[:, component]
        )

        unobserved_component_metrics[name] = evaluate(
            original_components[unobserved_mask, component],
            predicted_components[unobserved_mask, component]
        )

    return {
        "overall": overall,
        "unobserved": unobserved,
        "components": component_metrics,
        "unobserved_components": unobserved_component_metrics
    }



# Aggregate metrics across test snapshots


def aggregate_metric_records(records):

    first = records[0]
    aggregated = {}

    for key, value in first.items():

        if isinstance(value, dict):

            aggregated[key] = aggregate_metric_records(
                [record[key] for record in records]
            )

        elif isinstance(value, (int, float)):

            values = np.asarray(
                [record[key] for record in records],
                dtype=np.float64
            )

            aggregated[key] = {
                "mean": float(np.mean(values)),
                "std": float(np.std(values)),
                "median": float(np.median(values)),
                "p95": float(np.percentile(values, 95))
            }

        else:
            aggregated[key] = value

    return aggregated



# Run complete test evaluation


def main():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Using device: {device}")

    # Load models and normalization statistics.
    model, velocity_mean, velocity_std, pod = load_models(device)

    # Load untouched test data.
    X_test = load_test_data()

    # Prepare deterministic sensor observations.
    test_loader = prepare_test_loader(
        X_test,
        velocity_mean,
        velocity_std
    )

    neural_records = []
    pod_records = []

    print("\nStarting reconstruction evaluation...")

    snapshot_number = 0

    for batch_number, batch in enumerate(test_loader):

        sensor_input, target, sensor_indices = batch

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

        # Evaluate each snapshot independently.
        for i in range(len(original)):

            neural_metrics = evaluate_snapshot(
                original[i],
                neural_prediction[i],
                indices[i]
            )

            pod_metrics = evaluate_snapshot(
                original[i],
                pod_prediction[i],
                indices[i]
            )

            neural_records.append(neural_metrics)
            pod_records.append(pod_metrics)

            snapshot_number += 1

        if (batch_number + 1) % 100 == 0:

            print(
                f"Evaluated {snapshot_number}/"
                f"{len(X_test.T)} snapshots"
            )

    # Aggregate results.
    results = {
        "experiment": {
            "case": CASE_NAME,
            "test_snapshots": snapshot_number,
            "sensor_count": N_SENSORS,
            "pod_modes": pod.n_modes,
            "pod_regularization": pod.regularization,
            "sensor_seed": SEED
        },
        "neural": aggregate_metric_records(neural_records),
        "gappy_pod": aggregate_metric_records(pod_records)
    }

    # Save aggregate and individual results.
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    save_metrics(
        results,
        RESULTS_DIR / "test_evaluation.json"
    )

    save_metrics(
        {
            "neural": neural_records,
            "gappy_pod": pod_records
        },
        RESULTS_DIR / "per_snapshot_metrics.json"
    )

    print("\nEvaluation completed!")
    print(f"Snapshots evaluated: {snapshot_number}")
    print(f"Results saved in: {RESULTS_DIR}")


if __name__ == "__main__":
    main()





