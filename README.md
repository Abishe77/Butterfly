# Butterfly
### Sparse-Sensor Reconstruction of Experimental 3D Fluid Velocity Fields

Butterfly is an independent **Scientific Machine Learning** project investigating how complete three-dimensional experimental fluid velocity fields can be reconstructed from a limited number of spatial measurements.

In experimental fluid mechanics, measurements are often available at only a finite number of locations. However, understanding the complete flow requires information about the velocity field throughout the spatial domain.

Butterfly approaches this as a scientific inverse problem: given a small number of spatial observations, how accurately can we recover the missing information?

The project investigates two complementary reconstruction approaches:

- **Classical reconstruction:** Proper Orthogonal Decomposition (POD) and regularized Gappy POD.
- **Neural reconstruction:** A geometry-aware attention-based architecture with cross-attention decoding and three-dimensional convolutional refinement.

Butterfly also includes a command-line interface (CLI) for dataset inspection, sensor configuration, user authentication, and experiment-related workflows, alongside a three-dimensional visualization application.

The broader objective is to investigate reliable data-driven reconstruction methods for experimentally measured physical fields.

---

## 1. The Scientific Problem

Consider an experiment in which the velocity of a fluid is measured at a limited number of spatial locations.

Each measurement provides information about the fluid at one location, but many applications require an estimate of the velocity throughout the entire experimental volume.

This creates a **sparse-measurement reconstruction problem**.

The three-dimensional velocity field is represented as:

$$
\mathbf{u}(x,y,z,t)=
\begin{bmatrix}
u(x,y,z,t)\\
v(x,y,z,t)\\
w(x,y,z,t)
\end{bmatrix}
$$

where $u$, $v$, and $w$ represent the three velocity components.

Given measurements at a subset of spatial locations, Butterfly estimates the complete velocity field over the domain.

The project investigates:

- Reconstruction from sparse spatial measurements.
- Reduced-order modeling using POD.
- Regularized Gappy POD reconstruction.
- Geometry-aware neural reconstruction.
- Reconstruction accuracy at unobserved locations.
- Sensitivity to sensor count and sensor placement.
- Robustness under different measurement conditions.
- Quantitative comparison between classical and neural approaches.

An important distinction is made between **observed** and **unobserved** locations.

Measurements are directly supplied at sensor locations. Therefore, reconstruction error over unobserved locations provides a more meaningful indication of how well a method recovers missing spatial information.

---

## 2. Experimental Dataset

Butterfly currently uses the `Case1_Gradient` configuration from a publicly available volumetric Particle Image Velocimetry (PIV) dataset.

### Dataset Reference

Ree, K., Hwang, J. H., & Song, M. (2026). *Volumetric PIV velocity fields for estimating the turbulent kinetic energy dissipation rate in a cylinder wake.* Mendeley Data, Version 1.

**DOI:** https://doi.org/10.17632/hvrnky8jcy.1

The dataset contains three-component volumetric PIV measurements of a cylinder wake.

### Dataset Characteristics

| Property | Value |
|---|---:|
| Original snapshots | 25,000 |
| Snapshots currently used | 24,000 |
| Spatial grid | 15 × 15 × 15 |
| Velocity components | 3 (u, v, w) |
| Features per snapshot | 10,125 |
| Sampling frequency | 200 Hz |
| Velocity scaling factor | 0.01 |
| Neural training sensor count | 100 |

Each snapshot contains three velocity components over a 15 × 15 × 15 spatial grid, resulting in 10,125 velocity values per snapshot.

The first 24,000 snapshots are currently used. The remaining 1,000 snapshots from the original dataset are not included in the current experimental pipeline.

### Temporal Data Partitioning

The loaded snapshots are partitioned chronologically into training, validation, and test subsets.

A 20-snapshot gap is maintained between consecutive partitions to reduce temporal leakage.

| Partition | Number of snapshots |
|---|---:|
| Training | 16,772 |
| Validation | 3,594 |
| Test | 3,594 |
| Temporal gaps | 40 |
| Total loaded snapshots | 24,000 |

The test partition is held out from model training and validation. It represents a later chronological segment of the same `Case1_Gradient` experimental dataset.

**Evaluation scope:** This is a temporally held-out evaluation within one experimental configuration. It does not establish generalization to an independent experimental case, a different flow condition, or a separate measurement campaign.

### Dataset Attribution and License

The original dataset is distributed under the **Creative Commons Attribution 4.0 International (CC BY 4.0)** license.

- **Authors:** K. Ree, J. H. Hwang, and M. Song
- **Repository:** Mendeley Data, Version 1
- **DOI:** https://doi.org/10.17632/hvrnky8jcy.1
- **License:** [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/)

The original experimental dataset is **not redistributed** in this repository. Users must obtain the data directly from the original Mendeley Data record and comply with its license and attribution requirements.

The reconstruction models, preprocessing pipeline, neural architecture, experiments, and analyses in Butterfly are independently implemented. The dataset authors are acknowledged as providers of the experimental data and should not be interpreted as authors or endorsers of this project.

---

## 3. Experimental Velocity Field

The project operates on volumetric experimental velocity measurements containing all three velocity components.

The following visualization illustrates the experimental velocity field used in the reconstruction experiments.

![Experimental velocity field](results/butterfly_exp_v_field.png)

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

These results describe the POD validation experiment. They are not directly comparable with the 100-sensor neural test results presented later.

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

This stage produces a spatially structured reconstruction of all three velocity components over the complete 15 × 15 × 15 grid.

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

The model checkpoint and other generated artifacts are excluded from version control.

---

## 7. Held-Out Test Evaluation

After training, the neural model was evaluated on the held-out chronological test partition containing 3,594 snapshots.

The neural reconstruction was compared against regularized Gappy POD using the same test snapshots and the same sparse sensor configuration.

### Evaluation Configuration

| Parameter | Value |
|---|---:|
| Experimental case | `Case1_Gradient` |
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

## 8. Multi-Seed Sensor-Placement Evaluation

A single sensor configuration may produce results that depend strongly on where the sensors are located.

To investigate this, Butterfly evaluates the neural reconstruction model and Gappy POD across multiple sensor-placement seeds and sensor budgets.

### Experimental Setup

Five sensor-placement seeds were evaluated:

`123, 42, 456, 789, 2026`

Five sensor budgets were considered:

`20, 50, 100, 200, 500`

For each seed and sensor budget:

- Both methods use the same sensor locations.
- Sensor configurations are evaluated on the same 3,594 held-out test snapshots.
- Sensor layouts are nested, allowing larger budgets to include additional measurement locations.
- Reconstruction errors are calculated using the same evaluation pipeline.

This produces **25 seed-budget comparisons**.

### Neural Reconstruction Results

The table reports the mean overall RMSE and standard deviation across the five placement seeds.

| Sensors | Mean RMSE | Standard Deviation |
|---:|---:|---:|
| 20 | 0.196013 | 0.003161 |
| 50 | 0.180200 | 0.005733 |
| 100 | 0.158557 | 0.006240 |
| 200 | 0.124294 | 0.007298 |
| 500 | 0.092404 | 0.002551 |

The results show a consistent reduction in neural reconstruction error as the sensor budget increases.

### Neural Network vs Gappy POD

Across the evaluated configurations, the neural model achieved lower overall RMSE than Gappy POD in **all 25 seed-budget comparisons**.

| Sensor budget | Neural wins | Total comparisons |
|---:|---:|---:|
| 20 | 5 | 5 |
| 50 | 5 | 5 |
| 100 | 5 | 5 |
| 200 | 5 | 5 |
| 500 | 5 | 5 |
| **Total** | **25** | **25** |

This provides additional evidence that the observed neural reconstruction advantage is not limited to a single sensor arrangement.

However, these experiments investigate placement sensitivity within one experimental case and one held-out temporal test partition. They do not establish generalization to independent experimental cases or robustness under measurement noise.

The reported standard deviations describe variation across the five placement seeds, not uncertainty across independent experimental datasets.

---

## 9. Three-Dimensional Reconstruction Visualization

The following comparison visualizes the Ground Truth experimental field, the Gappy POD reconstruction, and the neural reconstruction for the same representative test snapshot.

![Ground Truth vs Gappy POD vs Neural Network 3D reconstruction](results/neural/reconstruction_comparison_3d_t021129.png)

### Visualization Details

- **Ground Truth:** Original experimental velocity field.
- **Gappy POD:** Classical reduced-order reconstruction from sparse sensor observations.
- **Neural Network:** Reconstruction produced by the trained geometry-aware neural model.
- **Sensor configuration:** Identical 100 spatial sensor locations for both reconstruction methods.
- **Velocity representation:** Shared velocity color scale across the three panels.
- **Visualization:** Three-dimensional PyVista and VTK rendering with spatial slices, streamlines, and sensor locations.

The displayed snapshot is `t=021129`.

It was selected using the median neural unobserved-field RMSE across the test partition, rather than selecting a snapshot solely because it produced an unusually favorable result.

For this representative snapshot:

| Metric | Neural Network | Gappy POD |
|---|---:|---:|
| Unobserved-field RMSE | **0.132741** | 0.150296 |

The visualization provides a qualitative comparison, while the aggregate test metrics provide the quantitative evaluation across all 3,594 test snapshots.

---

## 10. Butterfly Command-Line Interface

Butterfly includes a modular command-line interface built using **Typer**.

The CLI provides an interface for interacting with the dataset, configuring spatial sensors, managing local users, and working with reconstruction-related functionality.

Rather than requiring users to modify Python scripts for every operation, the CLI organizes common project workflows into commands.

### 10.1 Dataset Inspection

The dataset commands provide information about the experimental data before running reconstruction experiments.

Implemented functionality includes:

- Inspecting dataset information.
- Exploring the available experimental data.
- Viewing snapshot and spatial-grid information.
- Understanding the structure of the velocity measurements.

The dataset inspection workflow also considers spatial coordinates and dataset attribution information.

### 10.2 Sensor Configuration

Butterfly provides commands for generating and configuring spatial sensor layouts.

Users can work with different sensor counts and spatial configurations, which can subsequently be used in reconstruction experiments.

This functionality supports controlled experiments in which sensor count and placement can be varied.

### 10.3 Local User Management and Authentication

Butterfly includes a local user identity system so that multiple users can work with the application independently.

Implemented functionality includes:

- Creating local user identities.
- Logging in and logging out.
- Managing user-specific experiment configurations.
- Associating configurations and sessions with their respective users.

Authentication and credential-handling functionality is separated into dedicated modules rather than being mixed into the command definitions.

### 10.4 PostgreSQL Persistence

Butterfly uses PostgreSQL for persistent application data.

The database is organized to support:

- User records.
- Experiment configurations.
- Sensor configuration information.
- User-associated sessions.
- Relationships between users and their saved configurations.

Database access is handled through dedicated connection and data-access modules.

Database credentials and local environment configuration are kept outside version control.

### 10.5 Metrics and Export

The CLI also includes functionality for working with reconstruction metrics and exporting reconstruction-related data.

This provides a structured way to access experiment outputs without requiring users to manually navigate every generated file.

### CLI Architecture

The CLI follows a modular structure:

| Component | Responsibility |
|---|---|
| `src/commands/` | CLI command definitions |
| `src/auth/` | Authentication and credential handling |
| `src/database/` | Database connections and persistence |
| `src/session_manager.py` | Session-related operations |
| `src/user_manager.py` | User management |
| `src/experiment_manager.py` | Experiment configuration management |
| `src/sensor_config.py` | Sensor configuration functionality |

The CLI is designed to separate user interaction, application logic, authentication, and database operations.

This makes it easier to extend Butterfly with additional scientific workflows while keeping the application organized.

---

## 11. Three-Dimensional Visualization Application

Butterfly includes a Godot-based visualization project under:

`visualization/butterfly-visualization/`

The visualization application provides a separate environment for displaying volumetric reconstruction data.

Its current project components include:

- Experimental data loading.
- Particle-based visualization.
- Volume boundary representation.
- Scene and visualization configuration.
- Sample reconstruction data.

The visualization layer is maintained separately from the Python reconstruction pipeline.

This separation allows scientific computation and visual presentation to evolve independently.

---

## 12. Evaluation Methodology and Limitations

The evaluation is designed to compare classical and neural reconstruction under aligned test conditions.

The following controls are used:

1. Both methods are evaluated on the same held-out test partition.
2. Both methods use identical sensor locations within each comparison.
3. The POD basis is constructed using training data only.
4. The neural model is trained using the training partition, with validation data used for model selection.
5. Reconstruction errors are evaluated over the complete field and separately over unobserved locations.
6. Multiple sensor-placement seeds are used to investigate sensitivity to sensor layout.
7. The representative visualization snapshot is selected using a defined median-error criterion.

### Current Scope

The current results establish a comparison within one experimental configuration, `Case1_Gradient`.

They do not yet establish:

- Generalization to independent experimental cases.
- Generalization to different cylinder-wake conditions.
- Robustness under measurement noise.
- Physical consistency or conservation-law satisfaction beyond the reported reconstruction metrics.
- Generalization across separate experimental measurement campaigns.

The five-seed evaluation provides evidence about sensor-placement sensitivity, but it does not replace independent-case validation.

These limitations define important directions for further investigation.

---

## 13. Repository Structure

The repository is organized into scientific computation, CLI application, visualization, experiments, and supporting data.

```text
Butterfly/
│
├── artifacts/
│   └── neural/
│       └── best_model.pt
│
├── dataset/
│   └── Case1_Gradient/
│
├── docs/
│
├── experiments/
│   ├── pod_experiment.py
│   └── test.py
│
├── results/
│   ├── neural/
│   │   ├── training_history.json
│   │   ├── test_evaluation.json
│   │   └── reconstruction_comparison_3d_t021129.png
│   │
│   ├── butterfly_exp_v_field.png
│   ├── colored_butterfly_exp_v_field.png
│   ├── gappy_pod_heatmap.png
│   ├── original_vs_fpod_vs_gpod_20nodes.png
│   ├── original_vs_fullpod_vs_gappypod.png
│   └── ...
│
├── src/
│   ├── auth/
│   ├── commands/
│   ├── database/
│   ├── data_loader.py
│   ├── metrics.py
│   ├── nn_dataset.py
│   ├── nn_model.py
│   ├── train_nn.py
│   ├── evaluate_nn.py
│   ├── visualize_comparison.py
│   ├── pod.py
│   ├── sensor_config.py
│   ├── session_manager.py
│   ├── user_manager.py
│   └── experiment_manager.py
│
├── visualization/
│   └── butterfly-visualization/
│       ├── data_loader.gd
│       ├── particle_visualizer.gd
│       ├── volume_boundary.gd
│       ├── main.tscn
│       └── project.godot
│
├── build_pod_basis.py
├── run_pod_placement.py
├── run_pod_regularization.py
├── run_pod_sweep.py
│
├── .gitignore
└── README.md
```

The structure above highlights the main project components. Additional experiment scripts, result files, and documentation may be present in their respective directories.

The original dataset, trained model checkpoint, local database credentials, and large generated per-snapshot evaluation outputs are not distributed through this repository.

---

## 14. Running the Project

### 14.1 Clone the Repository

```bash
git clone https://github.com/Abishe77/Butterfly.git
cd Butterfly
```

### 14.2 Prepare the Dataset

Download the original experimental dataset from its Mendeley Data record:

https://doi.org/10.17632/hvrnky8jcy.1

Place the extracted `Case1_Gradient` data under the local `dataset/` directory, following the layout expected by `src/data_loader.py`.

The dataset is not included in the Git repository.

### 14.3 Prepare the Python Environment

Create and activate a Python environment, then install the dependencies required by the source modules.

The project uses:

- **PyTorch** for neural model training and inference.
- **NumPy and SciPy** for scientific data processing and numerical experiments.
- **Typer** for the command-line interface.
- **Psycopg** for PostgreSQL connectivity.
- **PyVista and VTK** for three-dimensional scientific visualization.

The exact dependency versions should be taken from the project's environment configuration, where available.

### 14.4 Configure the Database

The CLI uses PostgreSQL for persistent user and application data.

Create a local PostgreSQL database and configure the connection through the project's environment configuration.

Keep database credentials in the local environment file. Do not commit credentials or other secrets to version control.

### 14.5 Explore the CLI

The CLI is organized into modular command groups for dataset inspection, sensor configuration, user management, authentication, metrics, and export operations.

Use the CLI help output to inspect the available commands and their arguments.

### 14.6 Run Neural Training

```bash
python -m src.train_nn
```

Training produces the neural checkpoint and training history in the local artifacts and results directories.

### 14.7 Run POD Experiments

The repository includes scripts for POD basis construction and related experiments.

```bash
python build_pod_basis.py
python run_pod_sweep.py
python run_pod_placement.py
python run_pod_regularization.py
```

Refer to each script for its configuration and data requirements.

### 14.8 Run Neural Evaluation and Visualization

The repository includes dedicated scripts for held-out test evaluation and three-dimensional comparison.

```bash
python -m src.evaluate_nn
python -m src.visualize_comparison
```

These workflows require the corresponding local dataset and model/POD artifacts to be available.

### 14.9 Open the Visualization Project

The Godot project is located at:

`visualization/butterfly-visualization/`

Open its `project.godot` file using Godot to inspect and run the visualization application.

---

## 15. Research Status

| Component | Status |
|---|---|
| Experimental dataset loading | Complete |
| Chronological data partitioning | Complete |
| Randomized POD basis construction | Complete |
| Gappy POD reconstruction baseline | Complete |
| POD sensor-placement experiments | Complete |
| POD regularization experiments | Complete |
| Neural dataset pipeline | Complete |
| Geometry-aware neural architecture | Complete |
| Neural model training (50 epochs) | Complete |
| Held-out neural test evaluation | Complete |
| Neural vs Gappy POD comparison | Complete |
| Five-seed sensor-placement evaluation | Complete |
| Multiple sensor-budget evaluation | Complete |
| Three-dimensional reconstruction visualization | Complete |
| Modular CLI architecture | Implemented |
| Dataset inspection commands | Implemented |
| Sensor configuration commands | Implemented |
| Local user authentication | Implemented |
| PostgreSQL persistence | Implemented |
| Metrics and export commands | Implemented |
| Godot visualization project | Implemented |
| Measurement-noise robustness | Future work |
| Independent experimental-case evaluation | Future work |
| Physical consistency analysis | Future work |

---

## 16. Future Directions

The current implementation establishes a baseline for sparse-sensor reconstruction of experimental three-dimensional flow fields.

Further research will investigate:

- **Measurement noise:** How realistic measurement uncertainty affects reconstruction performance.
- **Independent experimental cases:** Evaluation on additional experimental conditions to investigate generalization beyond the current dataset partition.
- **Physical consistency:** Further analysis of reconstructed flow structures and physically meaningful flow properties.
- **Reconstruction reliability:** Investigating failure cases and conditions under which reconstruction quality deteriorates.
- **Sensor placement:** Exploring whether sensor configurations can be selected more effectively for a fixed measurement budget.
- **Classical versus learned reconstruction:** More extensive comparisons with reduced-order and other scientific reconstruction methods.

The long-term objective is to develop and evaluate reliable data-driven methods for recovering experimentally measured physical fields from sparse observations.

---

## 17. Acknowledgements and Licensing

Butterfly uses experimental volumetric PIV data provided by:

Ree, K., Hwang, J. H., & Song, M. (2026). *Volumetric PIV velocity fields for estimating the turbulent kinetic energy dissipation rate in a cylinder wake.* Mendeley Data, Version 1.

https://doi.org/10.17632/hvrnky8jcy.1

The dataset is made available under the [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/) license.

The original dataset is not redistributed in this repository. Please refer to the original dataset record for access and licensing information.

The project-specific source code and experimental implementations are maintained separately from the original dataset. Refer to the repository's license information, if provided, for the terms governing reuse of the Butterfly code.

---

**Project:** Butterfly  
**Focus:** Scientific Machine Learning, Inverse Problems, Reduced-Order Modeling, Computational Fluid Dynamics  
**Primary methods:** Proper Orthogonal Decomposition, Gappy POD, Geometry-Aware Transformers, Cross-Attention, 3D CNNs  
**Application:** Sparse-sensor reconstruction of experimental three-dimensional velocity fields  
**Repository:** https://github.com/Abishe77/Butterfly
