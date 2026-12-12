
import sys
import json
import csv
import argparse
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt

# Add the project root to Python's import path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import load_dataset, split_dataset
from src.nn_dataset import SparseFlowDataset
from src.nn_model import ButterflyReconstructor
from src.pod import POD
from src.metrics import evaluate, evaluate_unobserved
from torch.utils.data import DataLoader

#exp design and configs

CASE_NAME = "Case1_Gradient"
N_SNAPSHOTS = 24000
N_TEST_SNAPSHOTS = None

SENSOR_SEEDS = [42 , 123, 456, 789, 2026]
SENSOR_COUNTS = [20, 50, 100, 200, 500]
NOISE_LEVELS = [0.00, 0.01, 0.03, 0.05, 0.10]

NOISE_SEED = 42
BATCH_SIZE = 4
GRID_SHAPE = (15, 15, 15)
N_POINTS = 3375
GRID_SPACING = 0.001

NEURAL_CHECKPOINT = (
    PROJECT_ROOT / "artifacts" / "neural" / "best_model.pt"
)

POD_ARTIFACT = (
    PROJECT_ROOT / "artifacts" / "pod_basis_200.npz"
)

CLEAN_RESULTS_DIR = PROJECT_ROOT / "results" / "neural"

RESULTS_DIR = (
    PROJECT_ROOT / "results" / "neural" / "noise_robustness"
)

FIGURES_DIR = RESULTS_DIR / "figures"

# Tolerance for checking the 0% noise control against the
# original clean experiment.
ZERO_NOISE_ATOL = 1e-7
ZERO_NOISE_RTOL = 1e-6


#noise generation

def generate_noisy_measurements(
    clean_measurements,
    velocity_std,
    noise_level,
    rng
):
    '''
    what we are doing here is taking the same exp setup
    those 5 seeds and 5 sensors counts so 25 configs
    but that was clean measurement exp for both pod and NN
    here we add measurement noise to both reconstruction_batch()
    func , so the noise levels i could test with are
    0 (practically no noise) , 1% , 3% , 5% , 10%
    that zero is to keep this also count as 5 and another
    thing that zero could indicate is , it must need to
    match my original noise exp results , so now
    its 5 seeds x 5 sensor budgets x 5 noise levels = 125 config
    '''

    clean_measurements = np.asarray(
        clean_measurements,
        dtype=np.float32
    )

    velocity_std = np.asarray(
        velocity_std,
        dtype=np.float32
    )

    if clean_measurements.ndim != 2 or clean_measurements.shape[1] != 3:
        raise ValueError("Expected measurements with shape (n_points, 3)")

    if velocity_std.shape != (3,):
        raise ValueError("velocity_std must have shape (3,)")

    if noise_level < 0:
        raise ValueError("Noise level cannot be negative")

    noise = rng.standard_normal(
        clean_measurements.shape
    ).astype(np.float32)

    noise *= (
        noise_level * velocity_std[None, :]
    )

    return clean_measurements + noise


def generate_full_grid_noise(
    velocity_std,
    noise_level,
    rng
):
    velocity_std = np.asarray(
        velocity_std,
        dtype=np.float32
    )

    if velocity_std.shape != (3,):
        raise ValueError("velocity_std must have shape (3,)")

    if noise_level < 0:
        raise ValueError("Noise level cannot be negative")

    if noise_level == 0:
        return np.zeros(
            (N_POINTS, 3),
            dtype=np.float32
        )

    noise = rng.standard_normal(
        (N_POINTS, 3)
    ).astype(np.float32)

    noise *= noise_level * velocity_std[None, :]

    return noise

#reconstruction

def reconstruct_batch_noisy(
    model,
    pod,
    sensor_input,
    target,
    sensor_indices,
    full_grid_noise_batch,
    velocity_mean,
    velocity_std,
    device
):
    """
    Reconstruct a batch using noisy sensor measurements
    Both neural reconstruction and Gappy POD receive exactly
    the same physical measurement noise
    Ground truth targets remain completely untouched
    """

    sensor_input = sensor_input.to(device)
    target = target.to(device)

    # Convert sensor indices to NumPy for noise selection and pod
    indices_batch = sensor_indices.detach().cpu().numpy()

    # Select noise only at the observed sensor locations
    # Shape will be (batch_size, n_sensors, 3)
    batch_indices = np.arange(len(indices_batch))[:, None]

    selected_noise = full_grid_noise_batch[
        batch_indices,
        indices_batch
    ]

    velocity_std_np = np.asarray(
        velocity_std.detach().cpu().numpy()
        if isinstance(velocity_std, torch.Tensor)
        else velocity_std,
        dtype=np.float32
    )

    # Convert physical noise into normalized units for the neural model
    noise_normalized = (
        selected_noise / velocity_std_np[None, None, :]
    )

    noise_normalized = torch.as_tensor(
        noise_normalized,
        dtype=torch.float32,
        device=device
    )

    # Create a separate input so the original dataset remains unchanged
    noisy_sensor_input = sensor_input.clone()

    # Sensor input layout
    # [x, y, z, normalized_u, normalized_v, normalized_w]
    noisy_sensor_input[:, :, 3:6] += noise_normalized

    # Neural reconstruction receives noisy normalized measurements
    with torch.no_grad():
        neural_prediction = model(noisy_sensor_input)

    # Convert normalized neural predictions back to physical units
    mean_tensor = torch.as_tensor(
        velocity_mean,
        dtype=torch.float32,
        device=device
    ).view(1, 3, 1, 1, 1)

    std_tensor = torch.as_tensor(
        velocity_std,
        dtype=torch.float32,
        device=device
    ).view(1, 3, 1, 1, 1)

    neural_prediction = (
        neural_prediction * std_tensor + mean_tensor
    )

    # Ground truth is denormalized without adding any noise
    original = target * std_tensor + mean_tensor

    # Convert fields from (B, 3, 15, 15, 15)
    # to flattened (B, 10125), with component as the last dimension
    original = (
        original.permute(0, 2, 3, 4, 1)
        .reshape(len(indices_batch), -1)
        .cpu()
        .numpy()
    )

    neural_prediction = (
        neural_prediction.permute(0, 2, 3, 4, 1)
        .reshape(len(indices_batch), -1)
        .cpu()
        .numpy()
    )

    # Gappy POD receives the same noisy physical measurements.
    pod_predictions = []

    for i, indices in enumerate(indices_batch):

        sensor_features = (
            indices[:, None] * 3 + np.arange(3)
        ).reshape(-1)

        # Extract clean measurements from the untouched ground truth.
        clean_measurements = original[i, sensor_features]

        # Add the exact same noise used by the neural model.
        noisy_measurements = (
            clean_measurements + selected_noise[i].reshape(-1)
        )

        pod_prediction = pod.reconstruct_sparse(
            indices,
            noisy_measurements
        )

        pod_predictions.append(
            pod_prediction[:, 0]
        )

    pod_predictions = np.stack(
        pod_predictions,
        axis=0
    )

    return (
        original,
        neural_prediction,
        pod_predictions,
        indices_batch
    )


'''
now comes another problem , we should not keep the noise 
same , like imagine we have 24k snapshots , we should not
keep the noise same for all 24k snapshots , because its
2 min of recording so as time moves noise too varies ,
so even if the noise level is same , we can change the 
numerics , but the problem is we are testing against
pod vs NN , so both must receive same noise , but can vary
within the methods , like for example , imagine at 56th snapshot
pod receives A noise at point (z,x,y) for (u,v,w) so the
NN must also receive the same noise A at point (z,x,y) for
(u,v,w) , only then it becomes a fair comparison
but the A itself can change across its own test , but that
change must be same between those two

'''


def reconstruct_batch_clean(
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

    with torch.no_grad():
        neural_prediction = model(sensor_input)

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
    target = target * std + mean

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


#sensor layouts

def generate_nested_sensor_layouts(seed):

    rng = np.random.default_rng(seed)

    original_100 = rng.choice(
        N_POINTS,
        size=100,
        replace=False
    )

    remaining = np.setdiff1d(
        np.arange(N_POINTS),
        original_100
    )

    extra_rng = np.random.default_rng(seed + 1)

    additional_400 = extra_rng.choice(
        remaining,
        size=400,
        replace=False
    )

    sensor_order = np.concatenate([
        original_100,
        additional_400
    ])

    return {
        n: sensor_order[:n]
        for n in SENSOR_COUNTS
    }


#model and dataset loading

def load_models(device):

    print("\nLoading neural checkpoint...")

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

    print("Neural checkpoint loaded.")

    print("\nLoading POD basis...")

    pod = POD.load(POD_ARTIFACT)

    print("POD basis loaded.")

    return model, pod, velocity_mean, velocity_std


def load_test_data():

    print("\nLoading dataset...")

    X = load_dataset(
        n_snapshots=N_SNAPSHOTS,
        case=CASE_NAME
    )

    _, _, X_test = split_dataset(X)

    if N_TEST_SNAPSHOTS is not None:
        X_test = X_test[:, :N_TEST_SNAPSHOTS]

    print("Test data shape:", X_test.shape)

    return X_test


def prepare_test_loader(
    X_test,
    velocity_mean,
    velocity_std,
    sensor_count,
    sensor_indices,
    seed
):

    dataset = SparseFlowDataset(
        X_test,
        velocity_mean=velocity_mean,
        velocity_std=velocity_std,
        n_sensors=sensor_count,
        training=False,
        seed=seed,
        sensor_indices=sensor_indices
    )

    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )


#metric evals

def evaluate_gradient(original, predicted):

    original_field = original.reshape(
        *GRID_SHAPE,
        3
    )

    predicted_field = predicted.reshape(
        *GRID_SHAPE,
        3
    )

    original_gradients = []
    predicted_gradients = []

    for component in range(3):

        original_gradient = np.gradient(
            original_field[..., component],
            GRID_SPACING,
            GRID_SPACING,
            GRID_SPACING
        )

        predicted_gradient = np.gradient(
            predicted_field[..., component],
            GRID_SPACING,
            GRID_SPACING,
            GRID_SPACING
        )

        original_gradients.extend(original_gradient)
        predicted_gradients.extend(predicted_gradient)

    original_gradient_vector = np.concatenate([
        gradient.reshape(-1)
        for gradient in original_gradients
    ])

    predicted_gradient_vector = np.concatenate([
        gradient.reshape(-1)
        for gradient in predicted_gradients
    ])

    return evaluate(
        original_gradient_vector,
        predicted_gradient_vector
    )


def evaluate_snapshot(
    original,
    predicted,
    sensor_indices
):

    original_points = original.reshape(N_POINTS, 3)
    predicted_points = predicted.reshape(N_POINTS, 3)

    sensor_indices = np.asarray(
        sensor_indices,
        dtype=np.int64
    )

    observed_mask = np.ones(
        N_POINTS,
        dtype=bool
    )

    observed_mask[sensor_indices] = False

    if not observed_mask.any():
        raise ValueError("No unobserved locations")

    component_names = ["u", "v", "w"]

    components = {}
    unobserved_components = {}

    for component, name in enumerate(component_names):

        components[name] = evaluate(
            original_points[:, component],
            predicted_points[:, component]
        )

        unobserved_components[name] = evaluate(
            original_points[observed_mask, component],
            predicted_points[observed_mask, component]
        )

    return {
        "overall": evaluate(
            original,
            predicted
        ),

        "unobserved": evaluate_unobserved(
            original,
            predicted,
            sensor_indices
        ),

        "components": components,

        "unobserved_components": unobserved_components,

        "gradients": evaluate_gradient(
            original,
            predicted
        )
    }




def collect_metric_values(
    accumulator,
    metric_record,
    prefix=()
):

    for key, value in metric_record.items():

        path = prefix + (key,)

        if isinstance(value, dict):

            collect_metric_values(
                accumulator,
                value,
                path
            )

        elif isinstance(value, (int, float, np.integer, np.floating)):

            if value is not None and np.isfinite(value):

                accumulator.setdefault(
                    path,
                    []
                ).append(float(value))


def set_nested_value(dictionary, path, value):

    current = dictionary

    for key in path[:-1]:
        current = current.setdefault(key, {})

    current[path[-1]] = value


def aggregate_metric_values(accumulator):

    aggregated = {}

    for path, values in accumulator.items():

        values = np.asarray(
            values,
            dtype=np.float64
        )

        stats = {
            "mean": float(np.mean(values)),
            "std": float(np.std(values)),
            "median": float(np.median(values)),
            "p95": float(np.percentile(values, 95))
        }

        set_nested_value(
            aggregated,
            path,
            stats
        )

    return aggregated


#one complete seed exp

def run_configuration(
    model,
    pod,
    X_test,
    velocity_mean,
    velocity_std,
    sensor_seed,
    sensor_count,
    noise_level,
    noise_index,
    sensor_indices,
    device
):

    loader = prepare_test_loader(
        X_test,
        velocity_mean,
        velocity_std,
        sensor_count,
        sensor_indices,
        sensor_seed
    )

    velocity_std_np = np.asarray(
        velocity_std.detach().cpu().numpy()
        if isinstance(velocity_std, torch.Tensor)
        else velocity_std,
        dtype=np.float32
    )

    # Reset the RNG for every sensor budget.
    # Because the test loader has the same ordering and batch size,
    # nested sensor budgets receive the same full-grid noise for
    # each corresponding snapshot.
    rng = np.random.default_rng(
        np.random.SeedSequence([
            NOISE_SEED,
            sensor_seed,
            noise_index
        ])
    )

    # Only scalar metric values are retained.
    # Predictions, noisy fields and snapshot records are discarded
    # after each batch.
    accumulators = {
        "neural": {},
        "gappy_pod": {}
    }

    processed_snapshots = 0

    for sensor_input, target, batch_sensor_indices in loader:

        batch_size = sensor_input.shape[0]

        full_grid_noise_batch = np.stack([
            generate_full_grid_noise(
                velocity_std_np,
                noise_level,
                rng
            )
            for _ in range(batch_size)
        ])

        (
            original_batch,
            neural_batch,
            pod_batch,
            indices_batch
        ) = reconstruct_batch_noisy(
            model,
            pod,
            sensor_input,
            target,
            batch_sensor_indices,
            full_grid_noise_batch,
            velocity_mean,
            velocity_std,
            device
        )

        for i in range(batch_size):

            neural_metrics = evaluate_snapshot(
                original_batch[i],
                neural_batch[i],
                indices_batch[i]
            )

            pod_metrics = evaluate_snapshot(
                original_batch[i],
                pod_batch[i],
                indices_batch[i]
            )

            collect_metric_values(
                accumulators["neural"],
                neural_metrics
            )

            collect_metric_values(
                accumulators["gappy_pod"],
                pod_metrics
            )

        processed_snapshots += batch_size

        if processed_snapshots % 400 == 0:
            print(
                f"      Processed "
                f"{processed_snapshots}/{len(loader.dataset)} snapshots"
            )

        # Batch predictions and noise arrays go out of scope here.

    if processed_snapshots != len(loader.dataset):
        raise RuntimeError(
            "Snapshot count mismatch: "
            f"processed {processed_snapshots}, "
            f"expected {len(loader.dataset)}"
        )

    return {
        "sensor_seed": sensor_seed,
        "sensor_count": sensor_count,
        "noise_level": noise_level,
        "n_test_snapshots": processed_snapshots,
        "neural": aggregate_metric_values(
            accumulators["neural"]
        ),
        "gappy_pod": aggregate_metric_values(
            accumulators["gappy_pod"]
        )
    }



#zero noise validation against original clean results


def load_clean_baseline(seed):

    path = (
        CLEAN_RESULTS_DIR
        / f"sensor_seed_{seed}_comparison.json"
    )

    if not path.exists():
        raise FileNotFoundError(
            f"Clean baseline not found: {path}"
        )

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def get_metric_mean(
    result,
    method,
    region,
    metric="rmse"
):

    return float(
        result[method][region][metric]["mean"]
    )



def validate_zero_noise_result(
    result,
    baseline,
    seed,
    sensor_count
):

    comparisons = []

    baseline_configuration = baseline["configurations"][
        str(sensor_count)
    ]

    for method in ["neural", "gappy_pod"]:

        for region in ["overall", "unobserved"]:

            actual = get_metric_mean(
                result,
                method,
                region
            )

            expected = get_metric_mean(
                baseline_configuration,
                method,
                region
            )

            difference = abs(actual - expected)

            passed = np.isclose(
                actual,
                expected,
                atol=ZERO_NOISE_ATOL,
                rtol=ZERO_NOISE_RTOL
            )

            comparisons.append({
                "method": method,
                "region": region,
                "actual": actual,
                "baseline": expected,
                "absolute_difference": difference,
                "passed": bool(passed)
            })

            if not passed:

                raise AssertionError(
                    "\nZero-noise baseline mismatch!\n"
                    f"Seed: {seed}\n"
                    f"Sensors: {sensor_count}\n"
                    f"Method: {method}\n"
                    f"Region: {region}\n"
                    f"New result: {actual}\n"
                    f"Clean baseline: {expected}\n"
                    f"Difference: {difference}"
                )

    return comparisons


# across seed aggregation

def aggregate_seed_values(values):

    values = np.asarray(
        values,
        dtype=np.float64
    )

    return {
        "mean": float(np.mean(values)),
        "std": float(np.std(values, ddof=1)),
        "median": float(np.median(values)),
        "p95": float(np.percentile(values, 95))
    }


def build_noise_summary(configuration_results):

    summary = {
        "experiment": {
            "case": CASE_NAME,
            "n_snapshots_loaded": N_SNAPSHOTS,
            "n_test_snapshots": None,
            "sensor_seeds": SENSOR_SEEDS,
            "sensor_counts": SENSOR_COUNTS,
            "noise_levels": NOISE_LEVELS,
            "noise_seed": NOISE_SEED,
            "batch_size": BATCH_SIZE,
            "noise_definition": (
                "Independent component-wise Gaussian noise with "
                "standard deviation noise_level * training_velocity_std."
            ),
            "noise_application": (
                "Noise is generated on the complete 3375-point grid "
                "before sensor selection. NN and Gappy POD receive "
                "identical perturbations."
            ),
            "ground_truth_noise": False,
            "per_snapshot_records_saved": False
        },
        "noise_levels": {}
    }

    for noise_index, noise_level in enumerate(NOISE_LEVELS):

        noise_key = f"{noise_level:.2f}"

        summary["noise_levels"][noise_key] = {
            "sensor_counts": {}
        }

        for sensor_count in SENSOR_COUNTS:

            count_key = str(sensor_count)

            seed_results = {
                str(seed): configuration_results[
                    (noise_level, sensor_count, seed)
                ]
                for seed in SENSOR_SEEDS
            }

            neural_overall = []
            pod_overall = []
            neural_unobserved = []
            pod_unobserved = []
            improvements = []

            for seed in SENSOR_SEEDS:

                result = seed_results[str(seed)]

                neural_overall.append(
                    get_metric_mean(
                        result,
                        "neural",
                        "overall"
                    )
                )

                pod_overall.append(
                    get_metric_mean(
                        result,
                        "gappy_pod",
                        "overall"
                    )
                )

                neural_unobserved_value = get_metric_mean(
                    result,
                    "neural",
                    "unobserved"
                )

                pod_unobserved_value = get_metric_mean(
                    result,
                    "gappy_pod",
                    "unobserved"
                )

                neural_unobserved.append(
                    neural_unobserved_value
                )

                pod_unobserved.append(
                    pod_unobserved_value
                )

                improvement = (
                    (pod_unobserved_value - neural_unobserved_value)
                    / pod_unobserved_value
                    * 100
                    if pod_unobserved_value != 0
                    else None
                )

                improvements.append(improvement)

            improvements_array = np.asarray(
                improvements,
                dtype=np.float64
            )

            count_summary = {
                "n_test_snapshots": seed_results[
                    str(SENSOR_SEEDS[0])
                ]["n_test_snapshots"],

                "per_seed": seed_results,

                "neural": {
                    "overall": aggregate_seed_values(neural_overall),
                    "unobserved": aggregate_seed_values(neural_unobserved)
                },

                "gappy_pod": {
                    "overall": aggregate_seed_values(pod_overall),
                    "unobserved": aggregate_seed_values(pod_unobserved)
                },

                "neural_improvement_over_pod_percent": {
                    **aggregate_seed_values(improvements_array),
                    "per_seed": {
                        str(seed): float(improvements[i])
                        for i, seed in enumerate(SENSOR_SEEDS)
                    }
                }
            }

            summary["noise_levels"][noise_key][
                "sensor_counts"
            ][count_key] = count_summary

    summary["experiment"]["n_test_snapshots"] = (
        summary["noise_levels"][f"{NOISE_LEVELS[0]:.2f}"]
        ["sensor_counts"][str(SENSOR_COUNTS[0])]
        ["n_test_snapshots"]
    )

    return summary


#csv exports

def export_summary_csv(summary, path):

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    rows = []

    for noise_key, noise_data in summary["noise_levels"].items():

        for count_key, count_data in noise_data["sensor_counts"].items():

            for method in ["neural", "gappy_pod"]:

                for region in ["overall", "unobserved"]:

                    stats = count_data[method][region]

                    rows.append({
                        "noise_level": float(noise_key),
                        "sensor_count": int(count_key),
                        "seed": "across_seeds",
                        "method": method,
                        "region": region,
                        "metric": "rmse",
                        **stats
                    })

            improvement = count_data[
                "neural_improvement_over_pod_percent"
            ]

            rows.append({
                "noise_level": float(noise_key),
                "sensor_count": int(count_key),
                "seed": "across_seeds",
                "method": "neural_vs_gappy_pod",
                "region": "unobserved",
                "metric": "improvement_percent",
                "mean": improvement["mean"],
                "std": improvement["std"],
                "median": improvement["median"],
                "p95": improvement["p95"]
            })

            for seed, seed_result in count_data["per_seed"].items():

                for method in ["neural", "gappy_pod"]:

                    for region in ["overall", "unobserved"]:

                        stats = seed_result[method][region]["rmse"]

                        rows.append({
                            "noise_level": float(noise_key),
                            "sensor_count": int(count_key),
                            "seed": seed,
                            "method": method,
                            "region": region,
                            "metric": "rmse",
                            **stats
                        })

                neural_value = get_metric_mean(
                    seed_result,
                    "neural",
                    "unobserved"
                )

                pod_value = get_metric_mean(
                    seed_result,
                    "gappy_pod",
                    "unobserved"
                )

                rows.append({
                    "noise_level": float(noise_key),
                    "sensor_count": int(count_key),
                    "seed": seed,
                    "method": "neural_vs_gappy_pod",
                    "region": "unobserved",
                    "metric": "improvement_percent",
                    "mean": (
                        (pod_value - neural_value) / pod_value * 100
                        if pod_value != 0 else None
                    ),
                    "std": None,
                    "median": None,
                    "p95": None
                })

    fieldnames = [
        "noise_level",
        "sensor_count",
        "seed",
        "method",
        "region",
        "metric",
        "mean",
        "std",
        "median",
        "p95"
    ]

    with path.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(rows)



# Fig 1 Overall and unobserved RMSE vs sensor count


def plot_sensor_count_rmse(summary):

    FIGURES_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    fig, axes = plt.subplots(
        len(NOISE_LEVELS),
        2,
        figsize=(13, 4 * len(NOISE_LEVELS)),
        squeeze=False
    )

    for row, noise_level in enumerate(NOISE_LEVELS):

        noise_data = summary["noise_levels"][
            f"{noise_level:.2f}"
        ]["sensor_counts"]

        for col, region in enumerate(["overall", "unobserved"]):

            ax = axes[row, col]

            for method, label in [
                ("neural", "Neural"),
                ("gappy_pod", "Gappy POD")
            ]:

                means = []
                stds = []

                for sensor_count in SENSOR_COUNTS:

                    stats = noise_data[str(sensor_count)][
                        method
                    ][region]

                    means.append(stats["mean"])
                    stds.append(stats["std"])

                ax.errorbar(
                    SENSOR_COUNTS,
                    means,
                    yerr=stds,
                    marker="o",
                    capsize=4,
                    linewidth=1.8,
                    label=label
                )

            ax.set_xscale("log")
            ax.set_xticks(SENSOR_COUNTS)
            ax.set_xticklabels(SENSOR_COUNTS)

            ax.set_xlabel("Number of sensors")
            ax.set_ylabel("RMSE")

            region_title = (
                "Overall field"
                if region == "overall"
                else "Unobserved region"
            )

            ax.set_title(
                f"{noise_level * 100:g}% noise — {region_title}"
            )

            ax.grid(True, alpha=0.3)
            ax.legend()

    fig.suptitle(
        "Reconstruction RMSE under measurement noise",
        y=1.002
    )

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR / "sensor_count_rmse.png",
        dpi=300,
        bbox_inches="tight"
    )

    fig.savefig(
        FIGURES_DIR / "sensor_count_rmse.pdf",
        bbox_inches="tight"
    )

    plt.close(fig)



# Fig 2 Neural improvement over Gappy POD


def plot_neural_improvement(summary):

    fig, ax = plt.subplots(
        figsize=(9, 6)
    )

    for noise_level in NOISE_LEVELS:

        noise_data = summary["noise_levels"][
            f"{noise_level:.2f}"
        ]["sensor_counts"]

        means = []
        stds = []

        for sensor_count in SENSOR_COUNTS:

            stats = noise_data[str(sensor_count)][
                "neural_improvement_over_pod_percent"
            ]

            means.append(stats["mean"])
            stds.append(stats["std"])

        ax.errorbar(
            SENSOR_COUNTS,
            means,
            yerr=stds,
            marker="o",
            capsize=4,
            linewidth=1.8,
            label=f"{noise_level * 100:g}% noise"
        )

    ax.axhline(
        0,
        linestyle="--",
        linewidth=1
    )

    ax.set_xscale("log")
    ax.set_xticks(SENSOR_COUNTS)
    ax.set_xticklabels(SENSOR_COUNTS)

    ax.set_xlabel("Number of sensors")
    ax.set_ylabel("Unobserved RMSE improvement (%)")

    ax.set_title(
        "Neural improvement over Gappy POD"
    )

    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR / "neural_improvement.png",
        dpi=300,
        bbox_inches="tight"
    )

    fig.savefig(
        FIGURES_DIR / "neural_improvement.pdf",
        bbox_inches="tight"
    )

    plt.close(fig)



# Fig 3 Seed-level improvement heatmaps


def plot_seed_improvement_heatmaps(summary):

    fig, axes = plt.subplots(
        1,
        len(NOISE_LEVELS),
        figsize=(5 * len(NOISE_LEVELS), 5),
        squeeze=False
    )

    for col, noise_level in enumerate(NOISE_LEVELS):

        ax = axes[0, col]

        noise_data = summary["noise_levels"][
            f"{noise_level:.2f}"
        ]["sensor_counts"]

        matrix = np.zeros(
            (len(SENSOR_SEEDS), len(SENSOR_COUNTS)),
            dtype=np.float64
        )

        for row, seed in enumerate(SENSOR_SEEDS):

            for column, sensor_count in enumerate(SENSOR_COUNTS):

                improvement = noise_data[
                    str(sensor_count)
                ]["neural_improvement_over_pod_percent"][
                    "per_seed"
                ][str(seed)]

                matrix[row, column] = improvement

        image = ax.imshow(
            matrix,
            aspect="auto",
            cmap="coolwarm"
        )

        ax.set_xticks(
            np.arange(len(SENSOR_COUNTS))
        )

        ax.set_xticklabels(SENSOR_COUNTS)

        ax.set_yticks(
            np.arange(len(SENSOR_SEEDS))
        )

        ax.set_yticklabels(SENSOR_SEEDS)

        ax.set_xlabel("Number of sensors")
        ax.set_ylabel("Sensor seed")

        ax.set_title(
            f"{noise_level * 100:g}% noise"
        )

        for row in range(matrix.shape[0]):

            for column in range(matrix.shape[1]):

                ax.text(
                    column,
                    row,
                    f"{matrix[row, column]:.1f}%",
                    ha="center",
                    va="center",
                    fontsize=8
                )

        fig.colorbar(
            image,
            ax=ax,
            fraction=0.046,
            pad=0.04
        )

    fig.suptitle(
        "Seed-level neural improvement over Gappy POD",
        y=1.02
    )

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR / "seed_improvement_heatmap.png",
        dpi=300,
        bbox_inches="tight"
    )

    fig.savefig(
        FIGURES_DIR / "seed_improvement_heatmap.pdf",
        bbox_inches="tight"
    )

    plt.close(fig)


#main exp

def run_noise_robustness_experiment():

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    FIGURES_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("\n" + "=" * 65)
    print("BUTTERFLY — MEASUREMENT NOISE ROBUSTNESS EXPERIMENT")
    print("=" * 65)

    print("Device:", device)
    print("Sensor seeds:", SENSOR_SEEDS)
    print("Sensor counts:", SENSOR_COUNTS)
    print("Noise levels:", NOISE_LEVELS)

    total_configurations = (
        len(SENSOR_SEEDS)
        * len(SENSOR_COUNTS)
        * len(NOISE_LEVELS)
    )

    print("Total configurations:", total_configurations)

    print("\nLoading models...")

    model, pod, velocity_mean, velocity_std = load_models(device)

    print("\nLoading held-out test data...")

    X_test = load_test_data()

    print("\nLoading original clean baselines...")

    baselines = {
        seed: load_clean_baseline(seed)
        for seed in SENSOR_SEEDS
    }

    configuration_results = {}
    zero_noise_validation = []

    completed = 0

    for sensor_seed in SENSOR_SEEDS:

        print(f"\nSensor seed : {sensor_seed}")

        layouts = generate_nested_sensor_layouts(sensor_seed)

        for noise_index, noise_level in enumerate(NOISE_LEVELS):

            print(f"\nNoise level : {noise_level * 100:g}%")

            for sensor_count in SENSOR_COUNTS:

                completed += 1

                print(
                    f"\n[{completed}/{total_configurations}] "
                    f"Seed={sensor_seed}, "
                    f"Sensors={sensor_count}, "
                    f"Noise={noise_level * 100:g}%"
                )

                result = run_configuration(
                    model=model,
                    pod=pod,
                    X_test=X_test,
                    velocity_mean=velocity_mean,
                    velocity_std=velocity_std,
                    sensor_seed=sensor_seed,
                    sensor_count=sensor_count,
                    noise_level=noise_level,
                    noise_index=noise_index,
                    sensor_indices=layouts[sensor_count],
                    device=device
                )

                configuration_results[
                    (noise_level, sensor_count, sensor_seed)
                ] = result

                if noise_level == 0:

                    comparisons = validate_zero_noise_result(
                        result,
                        baselines[sensor_seed],
                        sensor_seed,
                        sensor_count
                    )

                    zero_noise_validation.extend([
                        {
                            "seed": sensor_seed,
                            "sensor_count": sensor_count,
                            **comparison
                        }
                        for comparison in comparisons
                    ])

                    print(
                        "      Zero-noise baseline: PASSED"
                    )

                print(
                    "      Neural unobserved RMSE:",
                    result["neural"]["unobserved"]["rmse"]["mean"]
                )

                print(
                    "      POD unobserved RMSE:",
                    result["gappy_pod"]["unobserved"]["rmse"]["mean"]
                )

    print("\nAll 125 configurations completed.")

    print("\nBuilding aggregate summary...")

    summary = build_noise_summary(
        configuration_results
    )

    summary["zero_noise_validation"] = {
        "passed": True,
        "comparisons": zero_noise_validation,
        "number_of_seed_budget_pairs": (
            len(SENSOR_SEEDS) * len(SENSOR_COUNTS)
        ),
        "number_of_metric_comparisons": len(
            zero_noise_validation
        ),
        "absolute_tolerance": ZERO_NOISE_ATOL,
        "relative_tolerance": ZERO_NOISE_RTOL
    }

    summary_path = (
        RESULTS_DIR / "noise_robustness_summary.json"
    )

    with summary_path.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=2,
            allow_nan=False
        )

    print("Saved:", summary_path)

    csv_path = (
        RESULTS_DIR / "noise_robustness_summary.csv"
    )

    export_summary_csv(
        summary,
        csv_path
    )

    print("Saved:", csv_path)

    print("\nGenerating figures...")

    plot_sensor_count_rmse(summary)
    plot_neural_improvement(summary)
    plot_seed_improvement_heatmaps(summary)

    print("\nFigures saved to:", FIGURES_DIR)

    print("\n" + "=" * 65)
    print("NOISE ROBUSTNESS EXPERIMENT COMPLETED")
    print("=" * 65)

    print("Configurations:", total_configurations)
    print("Zero-noise validation: PASSED")
    print("Snapshot-level records saved: NO")

    print("\nOutput directory:")
    print(RESULTS_DIR)



# Integration test


def run_integration_test():

    print("\nLoading actual Butterfly models...")

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    model, pod, velocity_mean, velocity_std = load_models(device)

    print("\nLoading test snapshots...")

    X = load_dataset(
        n_snapshots=N_SNAPSHOTS,
        case=CASE_NAME
    )

    _, _, X_test = split_dataset(X)

    X_test = X_test[:, :2]

    print("Test data shape:", X_test.shape)

    layouts = generate_nested_sensor_layouts(123)
    sensor_indices = layouts[100]

    dataset = SparseFlowDataset(
        X_test,
        velocity_mean=velocity_mean,
        velocity_std=velocity_std,
        n_sensors=100,
        training=False,
        seed=123,
        sensor_indices=sensor_indices
    )

    loader = DataLoader(
        dataset,
        batch_size=2,
        shuffle=False,
        num_workers=0
    )

    sensor_input, target, batch_sensor_indices = next(iter(loader))

    clean_original, clean_neural, clean_pod, clean_indices = (
        reconstruct_batch_clean(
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

    zero_noise = np.zeros(
        (2, N_POINTS, 3),
        dtype=np.float32
    )

    noisy_original, noisy_neural, noisy_pod, noisy_indices = (
        reconstruct_batch_noisy(
            model,
            pod,
            sensor_input,
            target,
            batch_sensor_indices,
            zero_noise,
            velocity_mean,
            velocity_std,
            device
        )
    )

    print("\nChecking output shapes...")

    print("Ground truth:", noisy_original.shape)
    print("Neural:", noisy_neural.shape)
    print("POD:", noisy_pod.shape)
    print("Sensor indices:", noisy_indices.shape)

    print("\nComparing clean and zero-noise outputs...")

    print(
        "Ground truth max difference:",
        np.max(np.abs(clean_original - noisy_original))
    )

    print(
        "Neural max difference:",
        np.max(np.abs(clean_neural - noisy_neural))
    )

    print(
        "POD max difference:",
        np.max(np.abs(clean_pod - noisy_pod))
    )

    assert clean_original.shape == (2, 10125)
    assert clean_neural.shape == (2, 10125)
    assert clean_pod.shape == (2, 10125)

    assert np.allclose(
        clean_original,
        noisy_original,
        rtol=0,
        atol=1e-7
    )

    assert np.allclose(
        clean_neural,
        noisy_neural,
        rtol=0,
        atol=1e-7
    )

    assert np.allclose(
        clean_pod,
        noisy_pod,
        rtol=0,
        atol=1e-7
    )

    print("\nINTEGRATION TEST PASSED!")
    print("Zero-noise reconstruction matches the clean pipeline.")


# Entry point


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Butterfly measurement-noise robustness experiment"
    )

    parser.add_argument(
        "--integration-test",
        action="store_true",
        help="Run the two-snapshot zero-noise integration test."
    )

    args = parser.parse_args()

    if args.integration_test:
        run_integration_test()
    else:
        run_noise_robustness_experiment()
