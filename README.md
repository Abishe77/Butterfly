# Butterfly

### Sparse-Sensor Reconstruction of Experimental 3D Fluid Velocity Fields

Butterfly is an independent Scientific Machine Learning project investigating the reconstruction of complete experimental fluid velocity fields from a limited number of spatial measurements.

In experimental fluid mechanics, measurements are often available only at a finite number of locations. However, understanding the flow requires information about the velocity field throughout the spatial domain.

Butterfly approaches this as an inverse problem: given a sparse collection of spatial observations, how accurately can the missing information be reconstructed?

The project compares two approaches:

- **Classical reconstruction:** Proper Orthogonal Decomposition (POD) and regularized Gappy POD.
- **Neural reconstruction:** A geometry-aware attention-based architecture with cross-attention decoding and three-dimensional convolutional refinement.

The project also includes a command-line interface for dataset inspection, sensor configuration, user management, and experiment workflows, together with a three-dimensional visualization application.

The broader objective is to investigate data-driven reconstruction methods for experimentally measured physical fields and understand how their performance changes with sensor availability, placement, and measurement uncertainty.

---

## 1. Scientific Problem

Consider an experiment in which the velocity of a fluid is measured at a limited number of spatial locations.

Each measurement provides information about the fluid at one location, but many scientific applications require an estimate of the velocity throughout the entire experimental volume.

This creates a sparse-measurement reconstruction problem.

The three-dimensional velocity field is represented as:

$$
\mathbf{u}(x,y,z,t)=
\begin{bmatrix}
u(x,y,z,t)\\
v(x,y,z,t)\\
w(x,y,z,t)
\end{bmatrix}
$$

where \(u\), \(v\), and \(w\) represent the three velocity components.

Given measurements at a subset of spatial locations, Butterfly estimates the complete velocity field over the domain.

The project investigates:

- Reconstruction from sparse spatial measurements.
- Reduced-order modeling using POD.
- Regularized Gappy POD reconstruction.
- Geometry-aware neural reconstruction.
- Reconstruction accuracy at unobserved locations.
- Sensitivity to sensor count and sensor placement.
- Robustness under measurement noise.
- Quantitative comparison between classical and neural approaches.

An important distinction is made between observed and unobserved locations. Measurements are directly supplied at sensor locations, so reconstruction error over unobserved locations provides a more meaningful assessment of how well a method recovers missing spatial information.

---

## 2. Experimental Dataset

Butterfly currently uses the `Case1_Gradient` configuration from a publicly available volumetric Particle Image Velocimetry (PIV) dataset.

### Dataset Reference

Ree, K., Hwang, J. H., & Song, M. (2026). *Volumetric PIV velocity fields for estimating the turbulent kinetic energy dissipation rate in a cylinder wake.* Mendeley Data, Version 1.

**DOI:** https://doi.org/10.17632/hvrnky8jcy.1

**License:** [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)

The dataset contains three-component volumetric PIV measurements of a cylinder wake.

### Dataset Characteristics

| Property | Value |
|---|---:|
| Original snapshots | 25,000 |
| Snapshots currently used | 24,000 |
| Spatial grid | 15 × 15 × 15 |
| Velocity components | 3 (u, v, w) |
| Features per snapshot | 10,125 |

Each snapshot contains three velocity components over the spatial grid.

The original dataset is not redistributed in this repository. Users must obtain it from the original Mendeley Data record and comply with its license and attribution requirements.

### Temporal Data Partitioning

The loaded snapshots are partitioned chronologically into training, validation, and test subsets. A 20-snapshot gap is maintained between consecutive partitions to reduce temporal leakage.

| Partition | Snapshots |
|---|---:|
| Training | 16,772 |
| Validation | 3,594 |
| Test | 3,594 |
| Temporal gaps | 40 |
| Total loaded snapshots | 24,000 |

The test partition represents a later chronological segment of the same experimental configuration. It is not an independent experimental dataset or a separate measurement campaign.

---

## 3. Experimental Velocity Field

The project operates on volumetric experimental velocity measurements containing all three velocity components.

These measurements form the reference data used to evaluate sparse-sensor reconstruction methods. The complete experimental field serves as the ground truth against which reconstructed values are compared.

The reconstruction task is to estimate the full spatial field using only a subset of its available measurements.

---

## 4. Classical Reconstruction: POD and Gappy POD

Butterfly uses Proper Orthogonal Decomposition (POD) to construct a reduced-order representation of the experimental velocity field.

### 4.1 Proper Orthogonal Decomposition

POD identifies dominant spatial patterns, called modes, from the training data.

Instead of representing every velocity value independently, the original high-dimensional field can be approximated using a smaller collection of spatial modes and their corresponding coefficients.

A randomized POD basis is constructed using the training partition only. This prevents validation and test data from entering the basis construction process.

### 4.2 Regularized Gappy POD

Gappy POD reconstructs the complete field using measurements available at a limited number of sensor locations.

The sparse observations are used to estimate the coefficients of the retained POD modes through a regularized least-squares formulation.

The reconstruction can be expressed as:

$$
\hat{\mathbf{u}} = \mathbf{\Phi}\hat{\mathbf{a}}
$$

where \(\mathbf{\Phi}\) represents the retained POD basis and \(\hat{\mathbf{a}}\) represents the estimated modal coefficients.

Ridge regularization improves numerical stability when estimating modal coefficients from incomplete measurements.

The classical reconstruction experiments investigate:

- POD basis size and retained modes.
- Number of available spatial sensors.
- Sensitivity to sensor placement.
- Ridge regularization strength.
- Reconstruction error across the full field.
- Reconstruction error specifically at unobserved locations.

### 4.3 POD Sensor-Placement Validation

Sensor placement can significantly influence reconstruction quality.

Butterfly evaluates different spatial sensor configurations using multiple placement seeds to understand how much reconstruction performance changes with the selected sensor locations.

One completed POD validation experiment used:

| Parameter | Value |
|---|---:|
| POD modes | 200 |
| Number of sensors | 500 |
| Ridge regularization | 0.01 |
| Placement seeds | 5 |
| Mean unobserved-field RMSE | 0.115560 |
| Standard deviation | 0.003302 |

These values describe the POD validation experiment and should not be confused with the multi-budget comparisons presented later.

---

## 5. Neural Reconstruction Architecture

The neural reconstruction model is designed to recover a complete three-dimensional velocity field from sparse sensor measurements while incorporating the spatial geometry of the measurement locations.

The architecture consists of three principal stages.

### 5.1 Geometry-Aware Sensor Encoder

The sensor encoder processes sparse velocity measurements together with their spatial coordinates.

Transformer encoder blocks learn relationships between spatially distributed sensors, allowing the model to construct contextual representations of the observed flow field.

**Configuration:**

| Parameter | Value |
|---|---:|
| Encoder blocks | 4 |
| Embedding dimension | 128 |
| Attention heads | 4 |
| Feed-forward dimension | 256 |

### 5.2 Cross-Attention Spatial Decoder

The spatial decoder reconstructs the field at the required spatial query locations.

Cross-attention allows each spatial query to retrieve relevant information from the encoded sensor representations.

This provides a mechanism for relating sparse measurements to locations where the velocity field must be estimated.

**Configuration:**

| Parameter | Value |
|---|---:|
| Decoder blocks | 2 |
| Attention heads | 4 |
| Embedding dimension | 128 |

### 5.3 Three-Dimensional CNN Refinement

The decoder representations are further processed through a three-dimensional convolutional refinement network.

This stage produces a spatially structured reconstruction of all three velocity components over the complete grid.

### Model Summary

| Property | Value |
|---|---:|
| Architecture | Geometry-aware Transformer + cross-attention + 3D CNN |
| Embedding dimension | 128 |
| Attention heads | 4 |
| Encoder blocks | 4 |
| Decoder blocks | 2 |
| Feed-forward dimension | 256 |
| Trainable parameters | 1,094,235 |
| Training sensor count | 100 |
| Output grid | 15 × 15 × 15 × 3 |
| Framework | PyTorch |

---

## 6. Neural Model Training

The neural reconstruction model was trained for 50 epochs using the training partition, with validation loss monitored throughout training.

The training objective uses Mean Squared Error (MSE).

### Training Results

| Metric | Result |
|---|---:|
| Completed epochs | 50 |
| Initial validation loss | 0.946540 |
| Final validation loss | 0.557442 |
| Best validation epoch | 50 |
| Trainable parameters | 1,094,235 |

Validation loss decreased from 0.946540 at the first epoch to 0.557442 at epoch 50, corresponding to an approximately **41.1% reduction**.

The best model checkpoint is saved locally at:

`artifacts/neural/best_model.pt`

The training history is available in:

`results/neural/training_history.json`

Model checkpoints and other generated artifacts are excluded from version control.

---

## 7. Held-Out Test Evaluation

After training, the neural model was evaluated on the held-out chronological test partition containing 3,594 snapshots.

The neural reconstruction was compared against regularized Gappy POD using the same test snapshots and the same sparse sensor configuration.

### Evaluation Configuration

| Parameter | Value |
|---|---:|
| Experimental configuration | `Case1_Gradient` |
| Test snapshots | 3,594 |
| Number of sensors | 100 |
| POD modes | 200 |
| POD ridge regularization | 0.01 |
| Sensor placement seed | 123 |

Both approaches use the same sensor locations and test snapshots for this comparison.

### 7.1 Aggregate Test Results

The following table reports mean errors across the held-out test snapshots.

| Metric | Neural Network | Gappy POD |
|---|---:|---:|
| MSE | **0.031674** | 0.041981 |
| RMSE | **0.153037** | 0.175427 |
| MAE | **0.056423** | 0.068463 |
| Relative error (%) | **57.29** | 65.20 |

The neural model achieved lower mean error across all four reported metrics in this evaluation.

Relative to Gappy POD, the neural model reduced:

- Mean MSE by approximately **24.55%**.
- Mean RMSE by approximately **12.75%**.
- Mean MAE by approximately **17.58%**.
- Mean relative error by approximately **12.13%**.

These improvements describe the evaluated configuration and test partition. They should not be interpreted as universal performance guarantees.

### 7.2 Unobserved Spatial Reconstruction

Since sensor locations contain directly observed measurements, reconstruction quality at unobserved locations is especially important.

The following results report errors over spatial locations that were not included in the sparse sensor observations.

| Metric | Neural Network | Gappy POD |
|---|---:|---:|
| Unobserved MSE | **0.032551** | 0.043187 |
| Unobserved RMSE | **0.155134** | 0.177896 |
| Unobserved MAE | **0.057529** | 0.069690 |
| Unobserved relative error (%) | **58.06** | 66.09 |

The neural model achieved approximately **12.80% lower unobserved-field RMSE** than Gappy POD under this test configuration.

This provides a more direct assessment of the model's ability to reconstruct missing spatial information.

### 7.3 Component-Wise Evaluation

The reconstruction is evaluated independently for the three velocity components.

Mean component-wise RMSE over the complete test field:

| Component | Neural Network | Gappy POD |
|---|---:|---:|
| u | **0.155396** | 0.179471 |
| v | **0.143938** | 0.164090 |
| w | **0.145226** | 0.165372 |

The neural model achieved lower mean component-wise RMSE for all three velocity components in this evaluation.

Detailed aggregate statistics, including standard deviation, median, and 95th percentile, are available in `results/neural/test_evaluation.json`.

---

## 8. Sensor-Count and Measurement-Noise Evaluation

Additional experiments investigate how reconstruction performance changes with the number of available sensors and the presence of measurement noise.

### 8.1 Noise-Free Sensor-Count Evaluation

The neural reconstruction model and Gappy POD were evaluated across five sensor-placement seeds and five sensor budgets.

**Experimental configuration:**

| Parameter | Value |
|---|---:|
| Sensor-placement seeds | 5 |
| Sensor budgets | 20, 50, 100, 200, 500 |
| Test snapshots per configuration | 3,594 |
| POD modes | 200 |
| Ridge regularization | 0.01 |

Both methods use identical sensor locations within each comparison and are evaluated on the same held-out snapshots.

The following table reports mean unobserved-field RMSE and relative neural improvement, averaged across the five sensor-placement seeds.

| Sensors | Neural Network RMSE | Gappy POD RMSE | Neural improvement |
|---:|---:|---:|---:|
| 20 | 0.196582 | 0.201040 | 2.22% |
| 50 | 0.181502 | 0.194748 | 6.82% |
| 100 | 0.160782 | 0.184524 | 12.89% |
| 200 | 0.127417 | 0.155583 | 18.13% |
| 500 | 0.096148 | 0.107338 | 10.43% |

The neural model achieved lower unobserved-field RMSE in all 25 seed-budget comparisons.

Both reconstruction methods generally improved as the number of sensors increased. The relative advantage of the neural model was largest at 200 sensors and became smaller at 500 sensors as Gappy POD approached its performance.

### 8.2 Measurement-Noise Experiment

A separate experiment investigated how measurement noise affects reconstruction performance.

Five relative noise levels were considered:

**0%, 1%, 3%, 5%, and 10%.**

Independent component-wise Gaussian noise was applied across the full experimental velocity field. Its standard deviation was defined relative to the training-data velocity standard deviation.

For each configuration, both methods received the same noisy sensor measurements and used identical sensor locations. The ground-truth velocity field remained clean for evaluation.

| Parameter | Value |
|---|---:|
| Sensor-placement seeds | 5 |
| Sensor budgets | 20, 50, 100, 200, 500 |
| Relative noise levels | 0%, 1%, 3%, 5%, 10% |
| Test snapshots per configuration | 3,594 |
| Total configurations | 125 |

The zero-noise results were validated against the previously established noise-free sensor-count baseline.

### 8.3 Neural Improvement Under Measurement Noise

The following table reports the mean percentage reduction in unobserved-field RMSE achieved by the neural model relative to Gappy POD, averaged across the five sensor-placement seeds.

| Sensors | 0% noise | 1% noise | 3% noise | 5% noise | 10% noise |
|---:|---:|---:|---:|---:|---:|
| 20 | 2.22% | 2.22% | 2.16% | 2.06% | 1.56% |
| 50 | 6.82% | 6.81% | 6.71% | 6.51% | 5.49% |
| 100 | 12.89% | 12.87% | 12.72% | 12.39% | 10.84% |
| 200 | 18.13% | 18.11% | 17.91% | 17.53% | 15.62% |
| 500 | 10.43% | 10.42% | 10.27% | 9.98% | 8.53% |

The neural model retained lower reconstruction error than Gappy POD across all 125 seed-level configurations, including at the highest tested noise level.

Its relative advantage gradually decreased as measurement noise increased, but remained positive throughout the evaluated conditions.

![Sensor-count and measurement-noise robustness heatmap](results/neural/noise_robustness/figures/seed_improvement_heatmap.png)

**Figure:** Neural reconstruction improvement over Gappy POD in unobserved-field RMSE, across five sensor-placement seeds, five sensor budgets, and five measurement-noise levels. Positive values indicate lower RMSE for the neural model.

### 8.4 Interpretation

The experiments provide evidence that:

- Increasing the sensor budget reduces reconstruction error for both approaches.
- The neural model consistently outperforms Gappy POD across the tested sensor configurations.
- The relative neural advantage depends on the available sensor budget.
- The neural model maintains lower absolute reconstruction error under the tested measurement-noise conditions.
- Its relative advantage decreases gradually as noise increases.

The five seeds represent different sensor-placement configurations. They are not independent experimental datasets or independently trained neural models.

The noise experiment evaluates one independent Gaussian noise model on one experimental configuration and one temporally held-out test partition. It does not establish robustness to every possible measurement-noise distribution or generalization to independent experiments.

### 8.5 Experiment Outputs

The noise-robustness experiment produces:

- `results/neural/noise_robustness/noise_robustness_summary.json`
- `results/neural/noise_robustness/noise_robustness_summary.csv`
- `results/neural/noise_robustness/figures/seed_improvement_heatmap.png`

The JSON and CSV files contain the experiment metadata and per-configuration summary statistics. Additional figures and detailed experiment outputs are maintained separately from the main README.

---

## 9. Three-Dimensional Reconstruction Visualization

Butterfly includes a three-dimensional comparison of the experimental ground-truth velocity field, Gappy POD reconstruction, and neural reconstruction.

![Ground Truth vs Gappy POD vs Neural Network 3D reconstruction](results/neural/reconstruction_comparison_3d_t021129.png)

**Figure:** Three-dimensional comparison of Ground Truth, Gappy POD, and Neural Network reconstruction for snapshot `t=021129`.

The comparison uses identical sensor locations for both reconstruction methods, with 100 sensors and a shared velocity scale.

The visualization is generated using PyVista and VTK.

For this particular snapshot, the unobserved-field RMSE was:

| Method | Unobserved-field RMSE |
|---|---:|
| Gappy POD | 0.150296 |
| Neural Network | **0.132741** |

This visualization provides a qualitative comparison of the reconstructed spatial structures, while the quantitative experiments in the previous sections evaluate performance across the complete test partition.

---

## 10. Butterfly Command-Line Interface

Butterfly includes a command-line interface built with Typer.

The CLI is designed to provide a structured interface for interacting with the dataset, configuring sensors, and managing experiment configurations.

The CLI follows a modular command structure, separating individual workflows into dedicated command modules.

### 10.1 Dataset Commands

Dataset commands provide information about the available experimental data.

The inspection workflow includes:

- Dataset identification.
- Snapshot count.
- Spatial dimensions.
- Velocity components.
- Coordinate and spatial-position information.
- Dataset attribution and license information.

### 10.2 Sensor Configuration

The sensor configuration workflow allows users to define sensor layouts for reconstruction experiments.

Configurations include sensor count, spatial positions, and measurement-related settings.

The intention is to allow different sensor configurations to be created and compared without modifying the underlying reconstruction implementation.

### 10.3 User and Configuration Management

Butterfly includes local user identity and configuration management.

Users can create an identity, log in, and maintain experiment configurations separately.

The configuration workflow is designed to support multiple users working with their own sensor and experiment settings on the same local installation.

### 10.4 CLI Design

The CLI is intended to act as the parent interface for persistent experiment sessions.

Users can configure an experiment and subsequently use the selected configuration in the supported reconstruction and visualization workflows.

---

## 11. Three-Dimensional Visualization Application

Butterfly includes a visualization workflow for comparing reconstructed velocity fields.

The application is designed to display the ground-truth field, Gappy POD reconstruction, and neural reconstruction together.

The comparison uses the same sensor configuration and temporal position so that differences between reconstruction methods can be inspected directly.

The visualization workflow is intended to support:

- Three-dimensional inspection of velocity fields.
- Comparison between classical and neural reconstructions.
- Inspection of spatial reconstruction errors.
- Experiment configuration and sensor-layout changes.
- Synchronized comparison of reconstruction methods.

The visualization is built around the experimental volume rather than treating the reconstruction as an isolated collection of numerical metrics.

---

## 12. Evaluation Methodology and Limitations

Butterfly uses a consistent evaluation methodology to compare classical and neural reconstruction approaches.

### 12.1 Fair Method Comparison

Within each experiment, both methods are evaluated using:

- The same held-out snapshots.
- Identical sensor locations.
- The same available sensor measurements.
- The same ground-truth velocity field.
- Consistent spatial evaluation locations.

For the measurement-noise experiment, both methods receive the same noisy sensor observations while the clean field remains the evaluation reference.

### 12.2 Unobserved-Field Evaluation

The primary reconstruction comparison focuses on locations that are not directly observed by sensors.

This avoids treating directly supplied measurements as evidence of successful reconstruction.

### 12.3 Multiple Sensor Placements

The sensor-count and noise experiments use five placement seeds:

`[42, 123, 456, 789, 2026]`

The reported mean and standard deviation across seeds describe variation among the evaluated sensor configurations.

They do not represent variation across independently trained neural models or independent experimental datasets.

### 12.4 Current Limitations

The current experiments have several limitations:

1. **Single experimental configuration:** Evaluation is currently limited to `Case1_Gradient`.
2. **Temporal holdout:** The test partition is chronologically separated from training and validation data, but comes from the same experimental configuration.
3. **Sensor placement:** The current multi-seed experiments evaluate selected sensor-placement configurations rather than establishing an optimal placement strategy.
4. **Measurement noise:** Robustness has been investigated using independent component-wise Gaussian noise at the tested levels. Other noise distributions and spatially correlated measurement errors remain untested.
5. **Physical consistency:** The current neural objective has not yet incorporated an explicit divergence-free constraint.
6. **Model generalization:** Performance on independent experimental cases and different flow conditions has not yet been established.

These limitations define the scope of the current results and guide the next stages of investigation.

---

## 13. Repository Structure

The repository is organized into separate areas for the data pipeline, neural reconstruction, classical reconstruction, experiments, visualization, and generated results.

```text
Butterfly/
│
├── artifacts/
│   └── neural/
│
├── dataset/
│   └── Case1_Gradient/
│
├── docs/
│
├── experiments/
│   ├── analyze_sensor_count.py
│   ├── plot_sensor_count.py
│   └── noise_robustness.py
│
├── results/
│   └── neural/
│       └── noise_robustness/
│           ├── noise_robustness_summary.json
│           ├── noise_robustness_summary.csv
│           └── figures/
│               └── seed_improvement_heatmap.png
│
├── src/
│   ├── commands/
│   ├── models/
│   ├── neural/
│   ├── pod/
│   └── ...
│
├── build_pod_basis.py
│
├── README.md
├── requirements.txt
└── .gitignore
```

Generated model checkpoints, original dataset files, and large intermediate artifacts are not intended to be committed to the repository.

The published noise experiment summary files and heatmap are explicitly included as reproducibility outputs.

---

## 14. Running the Project

### 14.1 Clone the Repository

```bash
git clone https://github.com/Abishe77/Butterfly.git
cd Butterfly
```

### 14.2 Create a Virtual Environment

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

Linux:

```bash
python -m venv .venv
source .venv/bin/activate
```

### 14.3 Install Dependencies

Upgrade pip and install the project dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The requirements file installs a compatible PyTorch build for the current environment. The standard installation does not guarantee CUDA support.

For GPU acceleration, install a CUDA-compatible PyTorch build separately using the official [PyTorch installation selector](https://pytorch.org/get-started/locally/).

### 14.4 Prepare the Dataset

Obtain the original experimental dataset from the source cited in Section 2.

Place the required files in the corresponding dataset directory:

```text
dataset/
└── Case1_Gradient/
```

The original dataset is not included in the GitHub repository.

### 14.5 Train the Neural Model

```bash
python -m src.train_nn
```

### 14.6 Build the POD Basis

```bash
python build_pod_basis.py
```

### 14.7 Run POD Experiments

```bash
python run_pod_sweep.py
```

```bash
python run_pod_placement.py
```

```bash
python run_pod_regularization.py
```

### 14.8 Evaluate the Neural Model

```bash
python -m src.evaluate_nn
```

### 14.9 Run the Neural Visualization

```bash
python -m src.visualize_comparison
```

### 14.10 Analyze Sensor-Count Results

```bash
python experiments/analyze_sensor_count.py
```

### 14.11 Generate Sensor-Count Plots

```bash
python experiments/plot_sensor_count.py
```

### 14.12 Run the Measurement-Noise Experiment

```bash
python experiments/noise_robustness.py
```

The measurement-noise experiment evaluates five sensor-placement seeds, five sensor budgets, and five noise levels, producing 125 configurations.

Its summary outputs are written under:

```text
results/neural/noise_robustness/
```

**Note:** The commands assume the required dataset, model artifacts, and project dependencies have been prepared. Generated outputs are written to their configured result directories.

---

## 15. Research Status

The following table summarizes the current state of the project.

| Component | Status |
|---|---|
| Experimental dataset integration | Completed |
| Chronological data partitioning | Completed |
| POD basis construction | Completed |
| Gappy POD reconstruction | Completed |
| POD regularization experiments | Completed |
| POD sensor-placement validation | Completed |
| Neural reconstruction architecture | Completed |
| Neural model training | Completed |
| Held-out test evaluation | Completed |
| Multi-seed sensor-count evaluation | Completed |
| Measurement-noise robustness experiment | Completed |
| Zero-noise baseline validation | Passed |
| Three-dimensional reconstruction visualization | Completed |
| CLI dataset inspection | Implemented |
| CLI sensor configuration | Implemented |
| CLI user and configuration management | Implemented |

The current experimental results establish a baseline comparison between neural reconstruction and regularized Gappy POD under different sensor budgets and tested Gaussian measurement-noise levels.

Further work will focus on physical consistency, alternative reconstruction representations, sensor placement, and independent experimental validation.

---

## 16. Future Directions

The next research stages will extend the current reconstruction framework while maintaining a controlled comparison against the established baselines.

### 16.1 Physics-Informed Reconstruction

Investigate the inclusion of a physics-based divergence loss in the neural reconstruction objective.

For an incompressible flow, the velocity field should satisfy the continuity constraint:

$$
\nabla \cdot \mathbf{u}
=
\frac{\partial u}{\partial x}
+
\frac{\partial v}{\partial y}
+
\frac{\partial w}{\partial z}
\approx 0
$$

The objective is to investigate whether explicitly encouraging this physical constraint improves reconstruction quality and physical consistency.

### 16.2 Implicit Neural Representations

Explore Implicit Neural Representations (INRs) as an alternative to the current three-dimensional CNN refinement stage.

Potential approaches include:

- Fourier feature embeddings.
- Sinusoidal Representation Networks (SIREN).
- Coordinate-based velocity-field representations.

These approaches will be compared against the existing architecture under equivalent sensor configurations and evaluation conditions.

### 16.3 Sensor-Placement Strategies

Investigate how sensor placement influences reconstruction quality, particularly under low sensor budgets.

Potential comparisons include:

- Random placement.
- Uniform placement.
- Fixed spatial layouts.
- Greedy sensor placement.

The objective is to determine whether sensor-placement strategies provide measurable improvements over the existing configurations before considering more complex adaptive placement approaches.

### 16.4 Independent Experimental Validation

Evaluate reconstruction performance on additional experimental cases and flow conditions.

This is necessary to determine whether the learned reconstruction relationships generalize beyond the current temporal test partition.

### 16.5 Further Measurement-Noise Evaluation

Extend the existing noise experiment to investigate additional measurement-error models, including spatially correlated noise and other perturbation distributions.

The goal is to understand the conditions under which different reconstruction methods remain reliable.

---

## 17. Acknowledgements and Licensing

### Experimental Data

The experimental velocity measurements used in this project are provided by the original dataset authors, K. Ree, J. H. Hwang, and M. Song.

The complete dataset citation and license information are provided in [Section 2](#2-experimental-dataset).

### Project Implementation

Butterfly is an independent research and software implementation.

The reconstruction architecture, classical reconstruction pipeline, experiment scripts, CLI, and visualization workflows are developed as part of this project.

The project does not claim ownership of the original experimental measurements and does not imply endorsement by the dataset authors.

### Project License

The licensing of the Butterfly source code is separate from the license governing the original experimental dataset.

Refer to the repository's `LICENSE` file for the applicable software license.

---

**Butterfly — Exploring the reconstruction of physical fields from incomplete observations.**
