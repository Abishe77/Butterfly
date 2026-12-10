
import numpy as np
import torch

from torch.utils.data import Dataset


GRID_SHAPE = (15, 15, 15)
N_POINTS = 15 * 15 * 15
N_FEATURES = N_POINTS * 3

GRID_SPACING = 0.001


def compute_velocity_statistics(X_train):
    """
    Calculate component-wise velocity statistics
    using training snapshots only.

    X_train shape: (10125, n_snapshots)
    """

    if X_train.ndim != 2 or X_train.shape[0] != N_FEATURES:
        raise ValueError("Unexpected training data shape")

    means = np.empty(3, dtype=np.float32)
    stds = np.empty(3, dtype=np.float32)

    for component in range(3):
        values = X_train[component::3, :]

        means[component] = values.mean()
        stds[component] = values.std()

    stds = np.maximum(stds, 1e-8)

    return means, stds


class SparseFlowDataset(Dataset):

    def __init__(
        self,
        X,
        velocity_mean,
        velocity_std,
        n_sensors=100,
        training=True,
        seed=42,
        sensor_indices = None
    ):
        """
        X shape: (10125, n_snapshots)

        Each item returns:
            sensor_input: (n_sensors, 6)
            target:       (3, 15, 15, 15)
            sensor_indices: (n_sensors,)
        """

        if X.ndim != 2 or X.shape[0] != N_FEATURES:
            raise ValueError("Unexpected dataset shape")

        if not 1 <= n_sensors <= N_POINTS:
            raise ValueError("Invalid sensor count")

        self.X = X
        self.n_snapshots = X.shape[1]

        self.n_sensors = n_sensors
        self.training = training
        self.seed = seed
        self.sensor_indices = sensor_indices

        if self.sensor_indices is not None:
            self.sensor_indices = np.asarray(
                self.sensor_indices,
                dtype= np.int64
            )

            if self.sensor_indices.shape != (self.n_sensors,):
                raise ValueError("Incorrect number of sensor indices")

            if np.any(self.sensor_indices < 0) or np.any(self.sensor_indices >= N_POINTS):
                raise ValueError("Sensor indices are outside the grid")

            if len(np.unique(self.sensor_indices)) != self.n_sensors:
                raise ValueError("Sensor indices must be unique")

        self.velocity_mean = np.asarray(
            velocity_mean,
            dtype=np.float32
        )

        self.velocity_std = np.asarray(
            velocity_std,
            dtype=np.float32
        )

        if self.velocity_mean.shape != (3,):
            raise ValueError("velocity_mean must have shape (3,)")

        if self.velocity_std.shape != (3,):
            raise ValueError("velocity_std must have shape (3,)")

        if np.any(self.velocity_std <= 0):
            raise ValueError("Velocity standard deviations must be positive")

        # Construct coordinates in the same flattening order
        # as the velocity arrays: (z, x, y, component).

        iz, ix, iy = np.meshgrid(
            np.arange(15),
            np.arange(15),
            np.arange(15),
            indexing="ij"
        )

        coordinates = np.stack(
            [
                ix / 14.0,
                iy / 14.0,
                iz / 14.0
            ],
            axis=-1
        )

        self.coordinates = coordinates.reshape(
            N_POINTS, 3
        ).astype(np.float32)

    def __len__(self):
        return self.n_snapshots

    def __getitem__(self, index):

        # Retrieve one complete velocity snapshot.

        snapshot = self.X[:, index].reshape(
            N_POINTS, 3
        )

        '''initially we placed sensors randomly for each
        snapshot for training and evaluation but real world
        sensors won't be teleported from place to place for each
        frame , it will be fixed throughout the experiment
        so this is what we implemented here , I mean I changed
        that part of code alone , from random placements 
        across snapshots to fixed placement throughout the
        exp

        '''

        if self.sensor_indices is not None:
            sensor_indices = self.sensor_indices

        elif self.training:
            sensor_indices = np.random.choice(
                N_POINTS,
                size = self.n_sensors,
                replace = False
            ) 
        else:
            rng = np.random.default_rng(self.seed)

            sensor_indices = rng.choice(
                N_POINTS,
                size = self.n_sensors,
                replace = False
            )       

        

        sensor_indices = np.asarray(
            sensor_indices,
            dtype=np.int64
        )

        # Extract sensor coordinates and measurements.

        sensor_coordinates = self.coordinates[
            sensor_indices
        ]

        sensor_velocities = snapshot[
            sensor_indices
        ]

        normalized_sensor_velocities = (
            sensor_velocities - self.velocity_mean
        ) / self.velocity_std

        sensor_input = np.concatenate(
            [
                sensor_coordinates,
                normalized_sensor_velocities
            ],
            axis=1
        )

        # Normalize the complete target field.

        normalized_field = (
            snapshot - self.velocity_mean
        ) / self.velocity_std

        # Convert to channel-first format for PyTorch Conv3D.

        target = normalized_field.reshape(
            *GRID_SHAPE, 3
        ).transpose(3, 0, 1, 2)

        sensor_input = np.ascontiguousarray(
            sensor_input,
            dtype=np.float32
        )

        target = np.ascontiguousarray(
            target,
            dtype=np.float32
        )

        return (
            torch.from_numpy(sensor_input),
            torch.from_numpy(target),
            torch.from_numpy(sensor_indices)
        )
