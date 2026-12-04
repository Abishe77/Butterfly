
import numpy as np
from pathlib import Path

from src.data_loader import load_dataset, split_dataset
from src.pod import POD
from src.metrics import evaluate, evaluate_unobserved, save_metrics


PROJECT_ROOT = Path(__file__).resolve().parent

N_SNAPSHOTS = 24000
N_MODES = 100
N_SENSORS = 50
N_POINTS = 15 * 15 * 15
REGULARIZATION = 0.01
GAP = 20
SEED = 42
CASE = "Case1_Gradient"

# Randomized SVD configuration
N_OVERSAMPLES = 20
N_ITER = 2


# Loading and splitting experimental data

print("Loading experimental data...")

X = load_dataset(N_SNAPSHOTS, case=CASE)

X_train, X_val, X_test = split_dataset(X, gap=GAP)

print("\nDataset split:")
print(f"Training   : {X_train.shape[1]}")
print(f"Validation : {X_val.shape[1]}")
print(f"Testing    : {X_test.shape[1]}")
print(f"Gap        : {GAP} snapshots per boundary")


# Constructing the POD basis

print("\nConstructing full-data randomized POD basis...")

pod = POD(
    n_modes=N_MODES,
    regularization=REGULARIZATION,
    n_oversamples=N_OVERSAMPLES,
    n_iter=N_ITER,
    random_state=SEED
)

pod.fit(X_train)


# Saving the POD basis

artifact_path = PROJECT_ROOT / "artifacts" / "pod_basis.npz"

pod.save(artifact_path)

print("\nPOD basis saved successfully.")


# Loading the saved basis for verification

pod = POD.load(artifact_path)


# Selecting virtual sensor locations

rng = np.random.default_rng(SEED)

sensor_indices = rng.permutation(N_POINTS)[:N_SENSORS]

sensor_features = (
    sensor_indices[:, None] * 3 + np.arange(3)
).reshape(-1)


# Extracting sparse validation measurements

measurements = X_val[sensor_features, :]


# Reconstructing validation velocity fields

print("\nReconstructing validation snapshots...")

prediction = pod.reconstruct_sparse(
    sensor_indices,
    measurements
)


# Evaluating reconstruction performance

overall_metrics = evaluate(X_val, prediction)

unobserved_metrics = evaluate_unobserved(
    X_val,
    prediction,
    sensor_indices
)


# Evaluating mean-flow baseline

mean_prediction = np.broadcast_to(
    pod.mean_flow,
    X_val.shape
)

mean_metrics = evaluate(X_val, mean_prediction)


# Preparing experimental results

results = {
    "method": "Regularized Gappy POD",
    "dataset": CASE,
    "split": "validation",
    "configuration": {
        "n_snapshots": N_SNAPSHOTS,
        "training_snapshots": X_train.shape[1],
        "validation_snapshots": X_val.shape[1],
        "test_snapshots": X_test.shape[1],
        "gap_snapshots": GAP,
        "n_modes": N_MODES,
        "n_sensors": N_SENSORS,
        "regularization": REGULARIZATION,
        "randomized_svd": {
            "oversamples": N_OVERSAMPLES,
            "power_iterations": N_ITER,
            "random_state": SEED
        },
        "sensor_seed": SEED,
        "sensor_indices": sensor_indices.tolist()
    },
    "metrics": {
        "overall": overall_metrics,
        "unobserved": unobserved_metrics,
        "mean_baseline": mean_metrics
    }
}


# Saving evaluation results

save_metrics(
    results,
    PROJECT_ROOT / "results" / "pod_validation.json"
)


# Displaying results

print("\nFull-data POD construction complete.")

print(f"Basis shape        : {pod.Phi.shape}")
print(f"Mean flow shape    : {pod.mean_flow.shape}")
print(f"Prediction shape   : {prediction.shape}")

print(f"\nOverall RMSE       : {overall_metrics['rmse']:.6f}")
print(f"Unobserved RMSE    : {unobserved_metrics['rmse']:.6f}")
print(f"Mean baseline RMSE : {mean_metrics['rmse']:.6f}")

print("\nArtifacts and evaluation results saved.")
