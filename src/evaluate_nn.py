
import numpy as np
import torch
from torch.utils.data import DataLoader
from pathlib import Path

from src.data_loader import load_dataset, split_dataset
from src.nn_dataset import SparseFlowDataset
from src.nn_model import ButterflyReconstructor
from src.pod import POD
from src.metrics import evaluate, evaluate_unobserved, save_metrics


# Configurations
PROJECT_ROOT = Path(__file__).resolve().parent.parent
CASE_NAME = "Case1_Gradient"
N_SNAPSHOTS = 24000
N_SENSORS = 100
BATCH_SIZE = 4
SEED = 123
SENSOR_COUNTS = [20, 50, 100, 200, 500]
MAX_SENSORS = max(SENSOR_COUNTS)
N_TEST_SNAPSHOTS = None

NEURAL_CHECKPOINT = (
    PROJECT_ROOT / "artifacts" / "neural" / "best_model.pt"
)

POD_ARTIFACT = (
    PROJECT_ROOT / "artifacts" / "pod_basis_200.npz"
)

RESULTS_DIR = PROJECT_ROOT / "results" / "neural"


def generate_nested_sensor_layouts(seed):

    # Recreate the exact original 100-sensor layout
    rng = np.random.default_rng(seed)

    original_100 = rng.choice(
        15 * 15 * 15,
        size=100,
        replace=False
    )

    # Find grid points not already in the original layout
    remaining = np.setdiff1d(
        np.arange(15 * 15 * 15),
        original_100
    )

    # Generate 400 additional unique sensor positions
    extra_rng = np.random.default_rng(seed + 1)

    additional_400 = extra_rng.choice(
        remaining,
        size=400,
        replace=False
    )

    # Combine original positions with additional positions
    sensor_order = np.concatenate([
        original_100,
        additional_400
    ])

    # Create nested layouts
    sensor_layouts = {
        n_sensors: sensor_order[:n_sensors]
        for n_sensors in SENSOR_COUNTS
    }

    return sensor_layouts


def load_models(device):

    checkpoint = torch.load(
        NEURAL_CHECKPOINT,
        map_location=device,
        weights_only=False
    )

    model = ButterflyReconstructor(
        **checkpoint["model_config"]
    ).to(device)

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
        case=CASE_NAME
    )

    _, _, X_test = split_dataset(X)

    # Select the first few held-out snapshots for the smoke test
    if N_TEST_SNAPSHOTS is not None:
        X_test = X_test[:, :N_TEST_SNAPSHOTS]

    print(f"Test snapshots: {X_test.shape[1]}")
    print(f"Test data shape: {X_test.shape}")

    return X_test


def prepare_test_loader(
    X_test,
    velocity_mean,
    velocity_std,
    sensor_indices
):
    n_sensors = len(sensor_indices)

    test_dataset = SparseFlowDataset(
        X_test,
        velocity_mean=velocity_mean,
        velocity_std=velocity_std,
        n_sensors=n_sensors,
        training=False,
        seed=SEED,
        sensor_indices=sensor_indices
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

    neural_prediction = neural_prediction * std + mean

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

        measurements = original[i, sensor_features]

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

def evaluate_gradient(original, predicted):

    original_field = original.reshape(15, 15, 15, 3)
    predicted_field = predicted.reshape(15, 15, 15, 3)

    component_names = ["u", "v", "w"]

    gradient_metrics = {}

    for component, name in enumerate(component_names):

        original_gradients = np.gradient(
            original_field[..., component],
            0.001,
            axis=(0, 1, 2)
        )

        predicted_gradients = np.gradient(
            predicted_field[..., component],
            0.001,
            axis=(0, 1, 2)
        )

        original_gradient = np.concatenate([
            gradient.reshape(-1)
            for gradient in original_gradients
        ])

        predicted_gradient = np.concatenate([
            gradient.reshape(-1)
            for gradient in predicted_gradients
        ])

        gradient_metrics[name] = evaluate(
            original_gradient,
            predicted_gradient
        )

    return gradient_metrics


def evaluate_snapshot(original, predicted, sensor_indices):

    overall = evaluate(original, predicted)

    unobserved = evaluate_unobserved(
        original,
        predicted,
        sensor_indices
    )

    original_components = original.reshape(-1, 3)
    predicted_components = predicted.reshape(-1, 3)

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

    gradient_metrics = evaluate_gradient(
        original,
        predicted
    )

    return {
        "overall": overall,
        "unobserved": unobserved,
        "components": component_metrics,
        "unobserved_components": unobserved_component_metrics,
        "gradients": gradient_metrics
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


# Run sensor-count generalisation experiment
def main():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Using device: {device}")

    # Load models and normalization statistics only once
    model, velocity_mean, velocity_std, pod = load_models(device)

    # Load held-out test data only once
    X_test = load_test_data()
    total_test_snapshots = X_test.shape[1]

    # Generate all nested sensor layouts
    sensor_layouts = generate_nested_sensor_layouts(SEED)

    # Store results for every sensor configuration
    all_results = {}
    all_per_snapshot_results = {}

    print("\nStarting sensor-count experiment")
    print(f"Snapshots per configuration: {total_test_snapshots}")

    # Evaluate each sensor budget
    for n_sensors in SENSOR_COUNTS:

        print(f"\nEvaluating configuration: {n_sensors} sensors")

        sensor_indices = sensor_layouts[n_sensors]

        # Prepare test loader with the selected sensor layout
        test_loader = prepare_test_loader(
            X_test,
            velocity_mean,
            velocity_std,
            sensor_indices
        )

        neural_records = []
        pod_records = []

        snapshot_number = 0

        # Evaluate every selected held-out test snapshot
        for batch_number, batch in enumerate(test_loader):

            sensor_input, target, batch_sensor_indices = batch

            original, neural_prediction, pod_prediction, indices = (
                reconstruct_batch(
                    model,
                    pod,
                    sensor_input,
                    target,
                    batch_sensor_indices,
                    velocity_mean,
                    velocity_std,
                    device
                )
            )

            # Evaluate each snapshot independently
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

            # Display progress
            if (batch_number + 1) % 100 == 0:

                print(
                    f"Progress: {snapshot_number}/"
                    f"{total_test_snapshots} snapshots"
                )

        # Aggregate metrics for this sensor configuration
        configuration_results = {
            "experiment": {
                "case": CASE_NAME,
                "test_snapshots": snapshot_number,
                "sensor_count": n_sensors,
                "pod_modes": pod.n_modes,
                "pod_regularization": pod.regularization,
                "sensor_seed": SEED,
                "sensor_layout": "nested",
                "sensor_indices": sensor_indices.tolist()
            },
            "neural": aggregate_metric_records(neural_records),
            "gappy_pod": aggregate_metric_records(pod_records)
        }

        # Store aggregate and individual results
        all_results[str(n_sensors)] = configuration_results

        all_per_snapshot_results[str(n_sensors)] = {
            "neural": neural_records,
            "gappy_pod": pod_records
        }

        print(f"\nCompleted {n_sensors}-sensor configuration")
        print(f"Snapshots evaluated: {snapshot_number}")

    # Save all configurations together
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    if N_TEST_SNAPSHOTS is None:
        comparison_file = "sensor_count_gradient_comparison.json"
        snapshot_file = "sensor_count_gradient_per_snapshot_metrics.json"
    else:
        comparison_file = "sensor_count_smoke_test_comparison.json"
        snapshot_file = "sensor_count_smoke_test_per_snapshot_metrics.json"

    save_metrics(
        {
            "experiment": {
                "name": "sensor_count_generalisation",
                "case": CASE_NAME,
                "sensor_counts": SENSOR_COUNTS,
                "test_snapshots": total_test_snapshots,
                "sensor_seed": SEED,
                "sensor_layout": "nested",
                "neural_checkpoint": str(NEURAL_CHECKPOINT),
                "pod_artifact": str(POD_ARTIFACT)
            },
            "configurations": all_results
        },
        RESULTS_DIR / comparison_file
    )

    save_metrics(
        all_per_snapshot_results,
        RESULTS_DIR / snapshot_file
    )

    print("\nSensor-count experiment completed!")

    for n_sensors in SENSOR_COUNTS:
        print(
            f"{n_sensors} sensors: "
            f"{all_results[str(n_sensors)]['experiment']['test_snapshots']} "
            f"snapshots evaluated"
        )

    print(f"\nResults saved in: {RESULTS_DIR}")
    print(f"Aggregate results: {comparison_file}")
    print(f"Per-snapshot results: {snapshot_file}")


if __name__ == "__main__":
    main()
