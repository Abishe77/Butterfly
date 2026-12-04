import numpy as np
import matplotlib.pyplot as plt
from scipy.io import loadmat

N_SNAPSHOTS = 1000  # 5 seconds of samples at 200 Hz
N_FEATURES = 15 * 15 * 15 * 3
N_MODES = 20
N_SENSORS = 50
N_POINTS = 15 * 15 * 15

X = np.empty((N_FEATURES, N_SNAPSHOTS), dtype=np.float32)


# Writing a func to load snapshots

def load_snapshot(index):
    path = f"dataset/Case1_Gradient/t={index:06d}.mat"

    data = loadmat(path)
    vel = data["vel"]

    u = vel["u"][0, 0] * 0.01
    v = vel["v"][0, 0] * 0.01
    w = vel["w"][0, 0] * 0.01

    velocity = np.stack([u, v, w], axis=-1)
    # stacking velocity components of each snapshot

    return velocity  # (z,x,y,c) c is components


# Loading first 1000 snapshots out of 24000

print("Loading snapshots...")

for i in range(N_SNAPSHOTS):
    snapshot = load_snapshot(i + 1)

    X[:, i] = snapshot.reshape(-1)
    # : selects all 10125 rows, while i selects particular time column


# Dataset validation

if not np.isfinite(X).all():
    raise ValueError("Dataset contains NaN or Inf values")


# Splitting train - validation - test sets
# We should not shuffle because this is time series data

train_end = int(N_SNAPSHOTS * 0.7)
val_end = int(N_SNAPSHOTS * 0.85)

X_train = X[:, :train_end]
X_val = X[:, train_end:val_end]
X_test = X[:, val_end:]


# Calculating mean flow from training data alone

mean_flow = X_train.mean(axis=1, keepdims=True)


# Reynolds decomposition

X_train_centered = X_train - mean_flow
X_val_centered = X_val - mean_flow
X_test_centered = X_test - mean_flow


# Performing the SVD decomposition

print("Performing SVD...")

U, S, Vt = np.linalg.svd(
    X_train_centered,
    full_matrices=False
)

'''
X = U x Sigma x V.T

X     : (10125, 700)
U     : (10125, 700)
Sigma : (700, 700)
V.T   : (700, 700)

NumPy returns only the diagonal elements
of Sigma as S, having shape (700,)
'''


# Calculating the energy contribution of each POD mode

energy = S**2
energy_ratio = energy / energy.sum()
cumulative_energy = np.cumsum(energy_ratio)


# Defining experimental configurations

MODE_COUNTS = [5, 10, 20, 30, 50, 75, 100]
SENSOR_COUNTS = [10, 20, 50, 100, 200, 500]

N_POINTS = 15 * 15 * 15

rng = np.random.default_rng(42)

# Generating a common sensor ordering
# This ensures smaller sensor configurations are subsets
# of larger sensor configurations

sensor_order = rng.permutation(N_POINTS)


# Function to evaluate reconstruction performance

def evaluate(original, predicted):

    error = original - predicted

    rmse = np.sqrt(np.mean(error**2))

    relative_error = (
        np.linalg.norm(error) /
        np.linalg.norm(original)
    ) * 100

    return rmse, relative_error


# Mean flow baseline
# Predicting the average flow without using any sensors

mean_prediction = np.broadcast_to(
    mean_flow,
    X_val.shape
)

mean_rmse, mean_relative = evaluate(
    X_val,
    mean_prediction
)

print("\nMean flow baseline")
print(f"RMSE: {mean_rmse:.6f} m/s")
print(f"Relative L2 error: {mean_relative:.4f}%")


# Storing experimental results

results = []

error_grid = np.full(
    (len(MODE_COUNTS), len(SENSOR_COUNTS)),
    np.nan
)


# Systematic validation experiment

print("\nStarting Gappy POD validation...")

for i, n_modes in enumerate(MODE_COUNTS):

    # Selecting the required number of spatial modes

    Phi = U[:, :n_modes]

    # Full-field POD reconstruction for comparison

    pod_coefficients = Phi.T @ X_val_centered

    pod_prediction = mean_flow + Phi @ pod_coefficients

    pod_rmse, pod_relative = evaluate(
        X_val,
        pod_prediction
    )

    for j, n_sensors in enumerate(SENSOR_COUNTS):

        # Skipping underdetermined configurations

        if n_sensors * 3 < n_modes:
            continue

        # Selecting virtual sensor positions

        sensor_indices = sensor_order[:n_sensors]

        # Mapping spatial points to velocity components

        sensor_features = (
            sensor_indices[:, None] * 3 + np.arange(3)
        ).reshape(-1)

        # Extracting sparse measurements
        # for all validation snapshots simultaneously

        measurements = X_val_centered[sensor_features, :]

        # Constructing the observation matrix

        A = Phi[sensor_features, :]

        # Estimating coefficients using least squares

        coefficients, residuals, rank, singular_values = (
            np.linalg.lstsq(
                A,
                measurements,
                rcond=None
            )
        )

        # Reconstructing all validation snapshots

        prediction = mean_flow + Phi @ coefficients

        # Evaluating reconstruction performance

        rmse, relative_error = evaluate(
            X_val,
            prediction
        )

        condition = np.linalg.cond(A)

        # Evaluating only unobserved locations

        unobserved_mask = np.ones(N_FEATURES, dtype=bool)

        unobserved_mask[sensor_features] = False

        unseen_rmse, unseen_relative = evaluate(
            X_val[unobserved_mask, :],
            prediction[unobserved_mask, :]
        )

        # Storing the experimental results

        results.append({
            "modes": n_modes,
            "sensors": n_sensors,
            "rank": rank,
            "condition": condition,
            "pod_rmse": pod_rmse,
            "rmse": rmse,
            "relative_error": relative_error,
            "unseen_rmse": unseen_rmse,
            "unseen_relative": unseen_relative
        })

        error_grid[i, j] = rmse

        print(
            f"Modes: {n_modes:3d} | "
            f"Sensors: {n_sensors:3d} | "
            f"RMSE: {rmse:.6f} | "
            f"Condition: {condition:.2f}"
        )


# Sorting configurations based on validation RMSE

results.sort(key=lambda result: result["rmse"])


# Displaying the best configurations

print("\nTop 10 configurations")

print(
    f"{'Modes':>6}"
    f"{'Sensors':>9}"
    f"{'RMSE':>12}"
    f"{'Unseen RMSE':>15}"
    f"{'L2 Error (%)':>15}"
    f"{'Condition':>12}"
)

print("-" * 69)

for result in results[:10]:

    print(
        f"{result['modes']:>6}"
        f"{result['sensors']:>9}"
        f"{result['rmse']:>12.6f}"
        f"{result['unseen_rmse']:>15.6f}"
        f"{result['relative_error']:>15.4f}"
        f"{result['condition']:>12.2f}"
    )


# Comparing the best configuration against mean flow

best = results[0]

improvement = (
    (mean_rmse - best["rmse"]) / mean_rmse
) * 100

print("\nBest validation configuration")
print(f"Modes: {best['modes']}")
print(f"Sensors: {best['sensors']}")
print(f"RMSE: {best['rmse']:.6f} m/s")
print(f"Full-field POD RMSE: {best['pod_rmse']:.6f} m/s")
print(f"Relative L2 error: {best['relative_error']:.4f}%")
print(f"Condition number: {best['condition']:.4f}")
print(f"Improvement over mean flow: {improvement:.2f}%")


# Visualizing the experimental results

fig, ax = plt.subplots(figsize=(11, 7))

im = ax.imshow(
    error_grid,
    cmap="viridis_r",
    aspect="auto"
)

ax.set_xticks(np.arange(len(SENSOR_COUNTS)))
ax.set_xticklabels(SENSOR_COUNTS)

ax.set_yticks(np.arange(len(MODE_COUNTS)))
ax.set_yticklabels(MODE_COUNTS)

ax.set_xlabel("Number of sensors")
ax.set_ylabel("Number of POD modes")

ax.set_title("Butterfly - Gappy POD Validation RMSE")

for i in range(len(MODE_COUNTS)):
    for j in range(len(SENSOR_COUNTS)):

        value = error_grid[i, j]

        if np.isfinite(value):

            ax.text(
                j, i,
                f"{value:.3f}",
                ha="center",
                va="center",
                color="black",
                bbox=dict(
                    facecolor="white",
                    alpha=0.7,
                    edgecolor="none"
                )
            )

        else:

            ax.text(
                j, i, "N/A",
                ha="center",
                va="center"
            )

fig.colorbar(im, ax=ax, label="RMSE (m/s)")

plt.tight_layout()

# Regularized Gappy POD validation

LAMBDA_VALUES = [0, 1e-6, 1e-5, 1e-4, 1e-3,
                 1e-2, 1e-1, 1, 10]

REG_SENSOR_COUNTS = [10, 20, 50, 100, 200, 500]

regularized_results = []

print("\nStarting regularized Gappy POD validation...")

for n_modes in MODE_COUNTS:

    Phi = U[:, :n_modes]

    for n_sensors in REG_SENSOR_COUNTS:

        # Selecting virtual sensor positions

        sensor_indices = sensor_order[:n_sensors]

        sensor_features = (
            sensor_indices[:, None] * 3 + np.arange(3)
        ).reshape(-1)

        # Extracting sparse measurements

        measurements = X_val_centered[sensor_features, :]

        # Constructing the observation matrix

        A = Phi[sensor_features, :]

        # Performing SVD on the observation matrix

        Ua, Sa, Vta = np.linalg.svd(
            A, full_matrices=False
        )

        projected_measurements = Ua.T @ measurements

        for lam in LAMBDA_VALUES:

            # Ordinary least squares when lambda is zero

            if lam == 0:

                if n_sensors * 3 < n_modes:
                    continue

                coefficients = np.linalg.lstsq(
                    A, measurements, rcond=None
                )[0]

            else:

                # Applying Tikhonov regularization

                weights = Sa / (Sa**2 + lam)

                coefficients = Vta.T @ (
                    weights[:, None] * projected_measurements
                )

            # Reconstructing the complete velocity field

            prediction = mean_flow + Phi @ coefficients

            # Evaluating reconstruction performance

            rmse, relative_error = evaluate(
                X_val, prediction
            )

            improvement = (
                (mean_rmse - rmse) / mean_rmse
            ) * 100

            regularized_results.append({
                "modes": n_modes,
                "sensors": n_sensors,
                "lambda": lam,
                "rmse": rmse,
                "relative_error": relative_error,
                "improvement": improvement
            })


# Finding the best configuration for each sensor count

print("\nBest regularized configurations")

print(
    f"{'Sensors':>8}"
    f"{'Modes':>8}"
    f"{'Lambda':>12}"
    f"{'RMSE':>12}"
    f"{'L2 Error (%)':>15}"
    f"{'Improvement (%)':>18}"
)

print("-" * 73)

best_by_sensor = []

for n_sensors in REG_SENSOR_COUNTS:

    candidates = [
        result for result in regularized_results
        if result["sensors"] == n_sensors
    ]

    best = min(candidates, key=lambda r: r["rmse"])

    best_by_sensor.append(best)

    print(
        f"{best['sensors']:>8}"
        f"{best['modes']:>8}"
        f"{best['lambda']:>12.6f}"
        f"{best['rmse']:>12.6f}"
        f"{best['relative_error']:>15.4f}"
        f"{best['improvement']:>18.2f}"
    )


# Comparing regularized and unregularized reconstruction

best_unregularized = [
    min(
        result["rmse"] for result in results
        if result["sensors"] == n_sensors
    )
    for n_sensors in REG_SENSOR_COUNTS
]

best_regularized = [
    result["rmse"] for result in best_by_sensor
]


# Visualizing the effect of regularization

plt.figure(figsize=(10, 6))

plt.plot(
    REG_SENSOR_COUNTS,
    best_unregularized,
    marker="o",
    label="Unregularized Gappy POD"
)

plt.plot(
    REG_SENSOR_COUNTS,
    best_regularized,
    marker="o",
    label="Gappy POD with tuned regularization"
)

plt.axhline(
    mean_rmse,
    linestyle="--",
    label="Mean flow baseline"
)

plt.xscale("log")
plt.xticks(REG_SENSOR_COUNTS, REG_SENSOR_COUNTS)

plt.xlabel("Number of sensors")
plt.ylabel("Validation RMSE (m/s)")
plt.title("Butterfly - Effect of Regularization")

plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()