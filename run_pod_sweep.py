
import csv
import json
import numpy as np

from pathlib import Path

from src.data_loader import load_dataset, split_dataset
from src.pod import POD
from src.metrics import evaluate, evaluate_unobserved


PROJECT_ROOT = Path(__file__).resolve().parent

N_SNAPSHOTS = 24000
N_MODES = [25, 50, 100, 150, 200]
N_SENSORS = [50, 100, 200, 500]

REGULARIZATION = 0.01
GAP = 20
SEED = 42

CASE = "Case1_Gradient"

N_OVERSAMPLES = 20
N_ITER = 2

BASIS_PATH = PROJECT_ROOT / "artifacts" / "pod_basis_200.npz"
RESULTS_PATH = PROJECT_ROOT / "results"


# Loading dataset and creating chronological partitions

print("Loading dataset...")

X = load_dataset(
    n_snapshots=N_SNAPSHOTS,
    case=CASE
)

X_train, X_val, X_test = split_dataset(
    X,
    gap=GAP
)

print(f"Training snapshots: {X_train.shape[1]}")
print(f"Validation snapshots: {X_val.shape[1]}")
print(f"Test snapshots: {X_test.shape[1]}")


# Training a common 200-mode POD basis

print("\nTraining 200-mode POD basis...")

pod = POD(
    n_modes=max(N_MODES),
    regularization=REGULARIZATION,
    n_oversamples=N_OVERSAMPLES,
    n_iter=N_ITER,
    random_state=SEED
)

pod.fit(X_train)
pod.save(BASIS_PATH)

print(f"Basis saved: {BASIS_PATH}")


# Loading the saved basis

pod = POD.load(BASIS_PATH)

print(f"Basis shape: {pod.Phi.shape}")


# Generating nested sensor locations

rng = np.random.default_rng(SEED)

sensor_order = rng.permutation(15 * 15 * 15)

max_sensors = max(N_SENSORS)

sensor_order = sensor_order[:max_sensors]


# Running validation experiments

results = []

for n_modes in N_MODES:

    print(f"\nTesting {n_modes} POD modes...")

    Phi = pod.Phi[:, :n_modes]

    for n_sensors in N_SENSORS:

        sensor_indices = sensor_order[:n_sensors]

        sensor_features = (
            sensor_indices[:, None] * 3 + np.arange(3)
        ).reshape(-1)

        measurements = X_val[sensor_features, :]

        sensor_mean = pod.mean_flow[sensor_features, :]

        measurements_centered = measurements - sensor_mean

        A = Phi[sensor_features, :]

        # Estimating POD coefficients using regularized least squares

        Ua, Sa, Vta = np.linalg.svd(
            A,
            full_matrices=False
        )

        weights = Sa / (
            Sa**2 + REGULARIZATION
        )

        coefficients = Vta.T @ (
            weights[:, None] *
            (Ua.T @ measurements_centered)
        )

        prediction = pod.mean_flow + Phi @ coefficients

        overall_metrics = evaluate(
            X_val,
            prediction
        )

        unobserved_metrics = evaluate_unobserved(
            X_val,
            prediction,
            sensor_indices
        )

        result = {
            "n_modes": n_modes,
            "n_sensors": n_sensors,
            "regularization": REGULARIZATION,
            "overall": overall_metrics,
            "unobserved": unobserved_metrics
        }

        results.append(result)

        print(
            f"Sensors: {n_sensors:3d} | "
            f"Overall RMSE: {overall_metrics['rmse']:.6f} | "
            f"Unobserved RMSE: {unobserved_metrics['rmse']:.6f}"
        )


# Sorting configurations by unobserved RMSE

results.sort(
    key=lambda item: item["unobserved"]["rmse"]
)


# Saving experiment results

RESULTS_PATH.mkdir(
    parents=True,
    exist_ok=True
)

json_path = RESULTS_PATH / "pod_sweep.json"

with open(json_path, "w", encoding="utf-8") as file:

    json.dump(
        {
            "method": "Regularized Gappy POD",
            "dataset": CASE,
            "split": "validation",
            "configuration": {
                "n_snapshots": N_SNAPSHOTS,
                "training_snapshots": X_train.shape[1],
                "validation_snapshots": X_val.shape[1],
                "test_snapshots": X_test.shape[1],
                "gap_snapshots": GAP,
                "mode_counts": N_MODES,
                "sensor_counts": N_SENSORS,
                "regularization": REGULARIZATION,
                "sensor_seed": SEED,
                "sensor_order": sensor_order.tolist(),
                "randomized_svd": {
                    "oversamples": N_OVERSAMPLES,
                    "power_iterations": N_ITER,
                    "random_state": SEED
                }
            },
            "results": results
        },
        file,
        indent=4,
        allow_nan=False
    )


csv_path = RESULTS_PATH / "pod_sweep.csv"

with open(csv_path, "w", newline="", encoding="utf-8") as file:

    writer = csv.writer(file)

    writer.writerow([
        "n_modes",
        "n_sensors",
        "regularization",
        "overall_rmse",
        "overall_mae",
        "overall_relative_error",
        "unobserved_rmse",
        "unobserved_mae",
        "unobserved_relative_error"
    ])

    for result in results:

        writer.writerow([
            result["n_modes"],
            result["n_sensors"],
            result["regularization"],
            result["overall"]["rmse"],
            result["overall"]["mae"],
            result["overall"]["relative_error"],
            result["unobserved"]["rmse"],
            result["unobserved"]["mae"],
            result["unobserved"]["relative_error"]
        ])


# Displaying best configurations

print("\nBest configurations:")

for result in results[:10]:

    print(
        f"Modes: {result['n_modes']:3d} | "
        f"Sensors: {result['n_sensors']:3d} | "
        f"Unobserved RMSE: {result['unobserved']['rmse']:.6f}"
    )


print(f"\nResults saved: {json_path}")
print(f"Results saved: {csv_path}")
