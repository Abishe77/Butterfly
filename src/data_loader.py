import numpy as np
from pathlib import Path
from scipy.io import loadmat

# Defining dataset paths

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_ROOT = PROJECT_ROOT / "dataset"

GRID_SHAPE = (15, 15, 15)
N_FEATURES = 15 * 15 * 15 * 3
VELOCITY_SCALE = 0.01


# Writing a func to load snapshots

def load_snapshot(index, case="Case1_Gradient"):

    path = DATASET_ROOT / case / f"t={index:06d}.mat"

    data = loadmat(path)
    vel = data["vel"]

    u = vel["u"][0, 0] * VELOCITY_SCALE
    v = vel["v"][0, 0] * VELOCITY_SCALE
    w = vel["w"][0, 0] * VELOCITY_SCALE

    velocity = np.stack([u, v, w], axis=-1)
    # stacking velocity components of each snapshot

    return velocity  # (z,x,y,c) c is components


# Loading multiple snapshots

def load_dataset(n_snapshots, case="Case1_Gradient", start_index=1):

    X = np.empty(
        (N_FEATURES, n_snapshots),
        dtype=np.float32
    )

    for i in range(n_snapshots):

        snapshot = load_snapshot(start_index + i, case)

        X[:, i] = snapshot.reshape(-1)
        # : selects all 10125 rows, while i selects particular time column

        if (i + 1) % 100 == 0:
            print(f"Loaded {i + 1}/{n_snapshots} snapshots")

    # Dataset validation

    if not np.isfinite(X).all():
        raise ValueError("Dataset contains NaN or Inf values")

    return X


# Splitting train - validation - test sets
# We should not shuffle because this is time series data

def split_dataset(X , train_ratio = 0.7 , val_ratio = 0.15 , gap = 20):
    n = X.shape[1]

    usable = n -2 * gap
    train_end = int(usable * train_ratio)
    val_end = int(usable * (train_ratio + val_ratio))

    train = X[: , :train_end]

    val_start = train_end + gap
    val_end = val_end + gap

    val = X[: , val_start:val_end]

    test_start = val_end + gap
    test = X[: , test_start:]

    return train , val , test

'''
WHat the above func does is it takes all 24k snapshots
from the dataset and splits them in three sets as usuals
with some temporal gap inbetween , to avoid overlapping
between sets , so here train = 16772 samples , starting
from 1st one , and validation is 3594 , like +20 after
training end , and test is 3594 again like +20 from val set
so skipping 20 + 20 which is 40 , so 40 snapshots got
excluded from 24k 

'''