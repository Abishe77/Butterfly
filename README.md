
# Butterfly
### Sparse-Sensor Reconstruction of Experimental 3D Fluid Velocity Fields

Butterfly is an independent Scientific Machine Learning project investigating the reconstruction of three-dimensional experimental fluid velocity fields from sparse spatial measurements.

The project explores two reconstruction approaches:

- **Classical reduced-order reconstruction:** Proper Orthogonal Decomposition (POD) and regularized Gappy POD.
- **Neural reconstruction:** A geometry-aware attention-based architecture with three-dimensional convolutional refinement.

The objective is to investigate how accurately a complete velocity field can be recovered from a limited number of spatially distributed sensors.

---

## 1. Scientific Problem

Experimental fluid measurements provide velocity information at a finite number of spatial locations. Reconstructing the complete flow field from these sparse observations is an inverse problem.

Let the measured velocity field be

\[
\mathbf{u}(x,y,z,t) =
\begin{bmatrix}
u(x,y,z,t)\\
v(x,y,z,t)\\
w(x,y,z,t)
\end{bmatrix}.
\]

Given measurements at a subset of spatial locations, the objective is to estimate the complete three-dimensional velocity field.

The project investigates reconstruction quality under different sensor counts and spatial configurations, using Gappy POD as a classical baseline and a neural architecture as an alternative.


## 2. Dataset

Butterfly uses the `Case1_Gradient` configuration from the publicly available experimental dataset:

**Ree, K., Hwang, J. H., & Song, M. (2026).**
*Volumetric PIV velocity fields for estimating the turbulent kinetic energy dissipation rate in a cylinder wake.*
Mendeley Data, Version 1.

https://doi.org/10.17632/hvrnky8jcy.1

The original dataset contains 25,000 snapshots of three-component volumetric Particle Image Velocimetry (PIV) measurements of a cylinder wake.

Butterfly currently uses the first 24,000 snapshots.

| Property | Value |
|---|---:|
| Original snapshots | 25,000 |
| Snapshots loaded | 24,000 |
| Spatial grid | 15 × 15 × 15 |
| Velocity components | 3 |
| Features per snapshot | 10,125 |
| Sampling frequency | 200 Hz |
| Velocity scaling | 0.01 |
| Initial neural sensor configuration | 100 |

### Temporal Data Partitioning

The 24,000 loaded snapshots are partitioned chronologically, with 20-snapshot gaps between consecutive partitions to reduce temporal leakage.

| Partition | Snapshots |
|---|---:|
| Training | 16,772 |
| Validation | 3,594 |
| Test | 3,594 |
| Temporal gaps | 40 |

The held-out test partition is kept separate from model training and validation.

The remaining 1,000 snapshots from the original dataset are not currently used.

### Dataset Attribution and License

The original dataset is distributed under the
[Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/) license.

The dataset itself is not redistributed in this repository. Users must obtain it from the original Mendeley Data record.

All reconstruction models, preprocessing pipelines, experiments and analyses in Butterfly are independently implemented.

The original dataset authors are acknowledged as data contributors and should not be interpreted as authors or endorsers of Butterfly.



## Dataset Attribution

Butterfly uses the `Case1_Gradient` dataset from the following
publicly available research dataset:

**Ree, K., Hwang, J. H., & Song, M. (2026).**
*Volumetric PIV velocity fields for estimating the turbulent
kinetic energy dissipation rate in a cylinder wake.*
Mendeley Data, Version 1.

https://doi.org/10.17632/hvrnky8jcy.1

The dataset contains experimental three-component volumetric
Particle Image Velocimetry (PIV) measurements of a cylinder wake.
Butterfly uses the `Case1_Gradient` configuration, consisting of
15 × 15 × 15 spatial velocity fields.

The dataset is distributed under the
[Creative Commons Attribution 4.0 International (CC BY 4.0)]
(https://creativecommons.org/licenses/by/4.0/) license.

The dataset itself is not redistributed in this repository.
All reconstruction models, preprocessing, experiments and
analyses in Butterfly are independently implemented.

Dataset attribution is provided to acknowledge the original
data contributors. The authors of the dataset should not be
interpreted as authors or endorsers of Butterfly.


## 3. Experimental Velocity Field

The project operates on three-dimensional velocity measurements containing all three velocity components.

![Experimental velocity field](results/butterfly_exp_v_field.png)

Additional visualization of the experimental velocity field:

![Colored experimental velocity field](results/colored_butterfly_exp_v_field.png)

## 4. Neural Reconstruction Architecture

The neural reconstruction model combines three main components:

1. **Sensor Encoder:** Geometry-aware Transformer blocks encode sparse velocity measurements and their spatial coordinates.
2. **Spatial Decoder:** Cross-attention allows spatial query locations to retrieve information from the encoded sensor representations.
3. **3D CNN Refinement:** Convolutional refinement produces the reconstructed three-component velocity field.

The architecture uses:

| Configuration | Value |
|---|---:|
| Embedding dimension | 128 |
| Attention heads | 4 |
| Encoder blocks | 4 |
| Decoder blocks | 2 |
| Feed-forward dimension | 256 |
| Trainable parameters | 1,094,235 |

The model accepts sparse sensor measurements and reconstructs all three velocity components over the 15 × 15 × 15 grid.

## 5. Gappy POD Baseline

A randomized POD basis is constructed using training data only.

The reconstruction uses regularized Gappy POD, estimating modal coefficients from sparse measurements through a regularized least-squares formulation.

The experiments investigate:

- POD basis size.
- Number of spatial sensors.
- Sensor placement sensitivity.
- Ridge regularization.
- Reconstruction error over unobserved spatial locations.

### 5.1 POD Reconstruction

Comparison of the original field, full POD reconstruction and Gappy POD reconstruction:

![Original versus full POD versus Gappy POD](results/original_vs_fullpod_vs_gappypod.png)

Comparison of reconstruction approaches under a sparse sensor configuration:

![Original, FPOD and Gappy POD comparison](results/original_vs_fpod_vs_gpod_20nodes.png)

### 5.2 Reconstruction Error

![Gappy POD reconstruction heatmap](results/gappy_pod_heatmap.png)

![POD reconstruction error](results/pod_reconstruction_error.png)

### 5.3 POD Energy Distribution

![Cumulative POD energy](results/cumulative_pod_energy.png)

### 5.4 Regularization Analysis

![Regularized versus unregularized Gappy POD](results/regularized_vs_unregularized_gappypod.png)

### 5.5 Validation Results

For the 200-mode, 500-sensor configuration, five sensor-placement seeds produced:

| Metric | Result |
|---|---:|
| Mean unobserved-field RMSE | 0.115560 |
| Standard deviation | 0.003302 |
| Ridge regularization | 0.01 |

These results are from the validation partition. The held-out test partition remains separate.

### 5.6 Sensor Placement Robustness

Sensor placement experiments evaluate how reconstruction quality changes across different spatial sensor configurations.

![Subsampled velocity field](results/subsampled_v_field.png)

The corresponding numerical results are available in:

- `results/pod_placement_robustness.csv`
- `results/pod_placement_robustness.json`

## 6. Neural Training Progress

The neural model is being trained using PyTorch with an MSE objective.

At the time of this initial repository release:

| Metric | Result |
|---|---:|
| Completed epochs | 16 |
| Best validation MSE | 0.658802 |
| Best checkpoint | Epoch 16 |
| Trainable parameters | 1,094,235 |

Training is ongoing. These are intermediate validation results, not final held-out test performance.

The neural and Gappy POD results should not be interpreted as a direct performance comparison because their evaluation metrics and configurations have not yet been aligned.

Training history is available in `results/neural/training_history.json`.

## 7. Repository Structure

```text
Butterfly/
│
├── src/
│   ├── data_loader.py
│   ├── metrics.py
│   ├── nn_dataset.py
│   ├── nn_model.py
│   ├── pod.py
│   └── train_nn.py
│
├── experiments/
│   ├── pod_experiment.py
│   └── test.py
│
├── results/
│   ├── neural/
│   │   └── training_history.json
│   ├── POD validation results
│   ├── Sensor placement experiments
│   ├── Regularization experiments
│   └── Scientific visualizations
│
├── build_pod_basis.py
├── run_pod_placement.py
├── run_pod_regularization.py
├── run_pod_sweep.py
└── README.md
```

The experimental dataset and generated model artifacts are excluded from version control.

## 8. Running the Project

Clone the repository:

```bash
git clone https://github.com/Abishe77/Butterfly.git
cd Butterfly
```

Prepare a Python environment with the dependencies required by the source modules.

Place the experimental dataset under the expected local `dataset/` directory.

To start neural model training:

```bash
python -m src.train_nn
```

The POD experiment scripts are available in the repository root:

```bash
python build_pod_basis.py
python run_pod_sweep.py
python run_pod_placement.py
python run_pod_regularization.py
```

Refer to the individual scripts for their experiment configurations and data requirements.

## 9. Current Research Status

- [x] Experimental dataset loading and chronological partitioning.
- [x] Randomized POD basis construction.
- [x] Gappy POD reconstruction baseline.
- [x] Sensor placement robustness experiments.
- [x] Regularization and sensor-count experiments.
- [x] Geometry-aware neural architecture.
- [x] Neural dataset pipeline.
- [x] Initial neural training and validation.
- [ ] Complete neural training.
- [ ] Evaluate neural reconstruction on the held-out test partition.
- [ ] Compare neural reconstruction and Gappy POD under identical conditions.
- [ ] Investigate reconstruction robustness under varying sensor counts and noise levels.

---

**Project:** Butterfly  
**Focus:** Scientific Machine Learning, Inverse Problems, Computational Fluid Dynamics  
**Repository:** https://github.com/Abishe77/Butterfly
