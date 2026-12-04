
import numpy as np
from pathlib import Path


class POD:

    def __init__(
        self,
        n_modes=100,
        regularization=0.01,
        n_oversamples=20,
        n_iter=2,
        random_state=42
    ):

        self.n_modes = n_modes
        self.regularization = regularization
        self.n_oversamples = n_oversamples
        self.n_iter = n_iter
        self.random_state = random_state

        self.mean_flow = None
        self.Phi = None
        self.singular_values = None

    # Learning dominant spatial modes using randomized SVD

    def fit(self, X_train):

        X_train = np.asarray(X_train, dtype=np.float32)

        if X_train.ndim != 2:
            raise ValueError("Training data must be a 2D matrix")

        n_features, n_snapshots = X_train.shape

        if not 1 <= self.n_modes <= min(n_features, n_snapshots):
            raise ValueError("Invalid number of POD modes")

        # Calculating mean flow using training data alone

        self.mean_flow = X_train.mean(
            axis=1,
            keepdims=True
        )

        # Reynolds decomposition

        X_centered = X_train - self.mean_flow

        # Choosing randomized projection dimensions

        projection_size = min(
            self.n_modes + self.n_oversamples,
            min(n_features, n_snapshots)
        )

        rng = np.random.default_rng(self.random_state)

        # Generating random projection matrix

        Omega = rng.standard_normal(
            (n_snapshots, projection_size)
        ).astype(np.float32)

        # Initial range approximation

        Y = X_centered @ Omega

        Q, _ = np.linalg.qr(Y, mode="reduced")

        # Power iterations improve dominant subspace approximation

        for _ in range(self.n_iter):

            Z = X_centered.T @ Q

            Qz, _ = np.linalg.qr(
                Z,
                mode="reduced"
            )

            Y = X_centered @ Qz

            Q, _ = np.linalg.qr(
                Y,
                mode="reduced"
            )

        # Projecting original data into the reduced subspace

        B = Q.T @ X_centered

        # Performing SVD on the smaller matrix

        Ub, S, _ = np.linalg.svd(
            B,
            full_matrices=False
        )

        # Recovering spatial POD modes

        self.Phi = Q @ Ub[:, :self.n_modes]

        self.singular_values = S

        del X_centered, Omega, Y, Z, Q, Qz, B, Ub

        return self

    # Full-field POD reconstruction

    def reconstruct_full(self, X):

        X_centered = X - self.mean_flow

        coefficients = self.Phi.T @ X_centered

        return self.mean_flow + self.Phi @ coefficients

    # Sparse reconstruction using regularized Gappy POD

    def reconstruct_sparse(self, sensor_indices, measurements):

        sensor_indices = np.asarray(sensor_indices)

        sensor_features = (
            sensor_indices[:, None] * 3 + np.arange(3)
        ).reshape(-1)

        measurements = np.asarray(measurements)

        if measurements.ndim == 1:
            measurements = measurements[:, None]

        # Centering sensor measurements

        sensor_mean = self.mean_flow[sensor_features, :]

        measurements_centered = measurements - sensor_mean

        # Constructing observation matrix

        A = self.Phi[sensor_features, :]

        # Performing SVD on observation matrix

        Ua, Sa, Vta = np.linalg.svd(
            A,
            full_matrices=False
        )

        # Estimating POD coefficients

        if self.regularization == 0:

            coefficients = np.linalg.lstsq(
                A,
                measurements_centered,
                rcond=None
            )[0]

        else:

            weights = Sa / (
                Sa**2 + self.regularization
            )

            coefficients = Vta.T @ (
                weights[:, None] *
                (Ua.T @ measurements_centered)
            )

        return self.mean_flow + self.Phi @ coefficients

    # Saving POD artifacts

    def save(self, path):

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        np.savez_compressed(
            path,
            mean_flow=self.mean_flow,
            Phi=self.Phi,
            singular_values=self.singular_values,
            n_modes=self.n_modes,
            regularization=self.regularization,
            n_oversamples=self.n_oversamples,
            n_iter=self.n_iter,
            random_state=self.random_state
        )

    # Loading previously saved POD artifacts

    @classmethod
    def load(cls, path):

        with np.load(path, allow_pickle=False) as data:

            model = cls(
                n_modes=int(data["n_modes"].item()),
                regularization=float(
                    data["regularization"].item()
                ),
                n_oversamples=int(
                    data["n_oversamples"].item()
                ) if "n_oversamples" in data else 20,
                n_iter=int(
                    data["n_iter"].item()
                ) if "n_iter" in data else 2,
                random_state=int(
                    data["random_state"].item()
                ) if "random_state" in data else 42
            )

            model.mean_flow = data["mean_flow"]
            model.Phi = data["Phi"]
            model.singular_values = data["singular_values"]

        return model
