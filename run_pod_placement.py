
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
    (100, 100),
    (150, 200),
    (200, 500)
]

PLACEMENT_SEEDS = [42, 123, 2026, 7, 99]

REGULARIZATION = 0.01
GAP = 20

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

print(f"Training snapshots: {X_train.shape[1]}")
print(f"Validation snapshots: {X_val.shape[1]}")
print(f"Test snapshots: {X_test.shape[1]}")


# Loading previously trained POD basis

print("\nLoading POD basis...")

pod = POD.load(BASIS_PATH)

print(f"Basis shape: {pod.Phi.shape}")


# Running sensor placement experiments

results = []

for n_modes, n_sensors in CONFIGURATIONS:

    print(
        f"\nTesting {n_modes} modes with {n_sensors} sensors..."
    )

    Phi = pod.Phi[:, :n_modes]

    for seed in PLACEMENT_SEEDS:

        rng = np.random.default_rng(seed)

        sensor_indices = rng.permutation(15 * 15 * 15)
        sensor_indices = sensor_indices[:n_sensors]

        sensor_features = (
            sensor_indices[:, None] * 3 + np.arange(3)
        ).reshape(-1)

        measurements = X_val[sensor_features, :]

        sensor_mean = pod.mean_flow[sensor_features, :]

        measurements_centered = measurements - sensor_mean

        A = Phi[sensor_features, :]

        # Estimating POD coefficients using ridge regularization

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
            "seed": seed,
            "regularization": REGULARIZATION,
            "overall": overall_metrics,
            "unobserved": unobserved_metrics
        }

        results.append(result)

        print(
            f"Seed: {seed:4d} | "
            f"Unobserved RMSE: "
            f"{unobserved_metrics['rmse']:.6f}"
        )


# Calculating mean and standard deviation across placements

summary = []

for n_modes, n_sensors in CONFIGURATIONS:

    group = [
        result for result in results
        if result["n_modes"] == n_modes
        and result["n_sensors"] == n_sensors
    ]

    rmse_values = np.array([
        result["unobserved"]["rmse"]
        for result in group
    ])

    mae_values = np.array([
        result["unobserved"]["mae"]
        for result in group
    ])

    relative_errors = np.array([
        result["unobserved"]["relative_error"]
        for result in group
    ])

    entry = {
        "n_modes": n_modes,
        "n_sensors": n_sensors,
        "n_placements": len(group),
        "mean_unobserved_rmse": float(rmse_values.mean()),
        "std_unobserved_rmse": float(rmse_values.std()),
        "mean_unobserved_mae": float(mae_values.mean()),
        "mean_unobserved_relative_error": float(
            relative_errors.mean()
        ),
        "individual_rmse": rmse_values.tolist()
    }

    summary.append(entry)


# Saving experiment results

RESULTS_PATH.mkdir(
    parents=True,
    exist_ok=True
)

json_path = RESULTS_PATH / "pod_placement_robustness.json"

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
                "regularization": REGULARIZATION,
                "placement_seeds": PLACEMENT_SEEDS
            },
            "individual_results": results,
            "summary": summary
        },
        file,
        indent=4,
        allow_nan=False
    )


csv_path = RESULTS_PATH / "pod_placement_robustness.csv"

with open(csv_path, "w", newline="", encoding="utf-8") as file:

    writer = csv.writer(file)

    writer.writerow([
        "n_modes",
        "n_sensors",
        "n_placements",
        "mean_unobserved_rmse",
        "std_unobserved_rmse",
        "mean_unobserved_mae",
        "mean_unobserved_relative_error"
    ])

    for entry in summary:

        writer.writerow([
            entry["n_modes"],
            entry["n_sensors"],
            entry["n_placements"],
            entry["mean_unobserved_rmse"],
            entry["std_unobserved_rmse"],
            entry["mean_unobserved_mae"],
            entry["mean_unobserved_relative_error"]
        ])


# Displaying placement robustness results

print("\nSensor placement robustness:")

for entry in summary:

    print(
        f"Modes: {entry['n_modes']:3d} | "
        f"Sensors: {entry['n_sensors']:3d} | "
        f"Mean RMSE: {entry['mean_unobserved_rmse']:.6f} | "
        f"Std: {entry['std_unobserved_rmse']:.6f}"
    )


print(f"\nResults saved: {json_path}")
print(f"Results saved: {csv_path}")
