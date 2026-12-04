
import csv
import json
import numpy as np

from pathlib import Path

from src.data_loader import load_dataset, split_dataset
from src.pod import POD
from src.metrics import evaluate, evaluate_unobserved


PROJECT_ROOT = Path(__file__).resolve().parent

N_SNAPSHOTS = 24000

CONFIGURATIONS = [
    (50, 50),
    (100, 50),
    (150, 50),
    (200, 50),
    (100, 100),
    (150, 100),
    (200, 100),
    (150, 200),
    (200, 200),
    (200, 500)
]

REGULARIZATION_VALUES = [
    0,
    0.0001,
    0.001,
    0.01,
    0.1,
    1,
    10
]

GAP = 20
SEED = 42

CASE = "Case1_Gradient"

BASIS_PATH = PROJECT_ROOT / "artifacts" / "pod_basis_200.npz"
RESULTS_PATH = PROJECT_ROOT / "results"


# Loading dataset and validation partition

print("Loading dataset...")

X = load_dataset(
    n_snapshots=N_SNAPSHOTS,
    case=CASE
)

X_train, X_val, X_test = split_dataset(
    X,
    gap=GAP
)

print(f"Validation snapshots: {X_val.shape[1]}")


# Loading previously trained POD basis

print("\nLoading POD basis...")

pod = POD.load(BASIS_PATH)

print(f"Basis shape: {pod.Phi.shape}")


# Generating the same nested sensor locations

rng = np.random.default_rng(SEED)

sensor_order = rng.permutation(15 * 15 * 15)


# Running regularization experiments

results = []

for n_modes, n_sensors in CONFIGURATIONS:

    print(
        f"\nTesting {n_modes} modes with {n_sensors} sensors..."
    )

    Phi = pod.Phi[:, :n_modes]

    sensor_indices = sensor_order[:n_sensors]

    sensor_features = (
        sensor_indices[:, None] * 3 + np.arange(3)
    ).reshape(-1)

    measurements = X_val[sensor_features, :]

    sensor_mean = pod.mean_flow[sensor_features, :]

    measurements_centered = measurements - sensor_mean

    A = Phi[sensor_features, :]

    # Computing SVD once for all regularization values

    Ua, Sa, Vta = np.linalg.svd(
        A,
        full_matrices=False
    )

    projected_measurements = Ua.T @ measurements_centered

    for regularization in REGULARIZATION_VALUES:

        # Estimating POD coefficients

        if regularization == 0:

            coefficients = np.linalg.lstsq(
                A,
                measurements_centered,
                rcond=None
            )[0]

        else:

            weights = Sa / (
                Sa**2 + regularization
            )

            coefficients = Vta.T @ (
                weights[:, None] *
                projected_measurements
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
            "regularization": regularization,
            "overall": overall_metrics,
            "unobserved": unobserved_metrics
        }

        results.append(result)

        print(
            f"Lambda: {regularization:8g} | "
            f"Unobserved RMSE: "
            f"{unobserved_metrics['rmse']:.6f}"
        )


# Sorting results by unobserved RMSE

results.sort(
    key=lambda item: item["unobserved"]["rmse"]
)


# Saving experiment results

RESULTS_PATH.mkdir(
    parents=True,
    exist_ok=True
)

json_path = RESULTS_PATH / "pod_regularization.json"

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
                "configurations": [
                    {
                        "n_modes": modes,
                        "n_sensors": sensors
                    }
                    for modes, sensors in CONFIGURATIONS
                ],
                "regularization_values": REGULARIZATION_VALUES,
                "sensor_seed": SEED,
                "sensor_order": sensor_order.tolist()
            },
            "results": results
        },
        file,
        indent=4,
        allow_nan=False
    )


csv_path = RESULTS_PATH / "pod_regularization.csv"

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

print("\nBest regularization configurations:")

for result in results[:15]:

    print(
        f"Modes: {result['n_modes']:3d} | "
        f"Sensors: {result['n_sensors']:3d} | "
        f"Lambda: {result['regularization']:8g} | "
        f"Unobserved RMSE: "
        f"{result['unobserved']['rmse']:.6f}"
    )


print(f"\nResults saved: {json_path}")
print(f"Results saved: {csv_path}")
