# Butterfly
### Sparse-Sensor Reconstruction of Experimental 3D Fluid Velocity Fields

Butterfly is an independent **Scientific Machine Learning** project investigating the reconstruction of complete three-dimensional experimental fluid velocity fields from a limited number of spatial measurements.

The project explores two complementary reconstruction approaches:

- **Classical reduced-order reconstruction:** Proper Orthogonal Decomposition (POD) and regularized Gappy POD.
- **Neural reconstruction:** A geometry-aware attention-based architecture with cross-attention decoding and three-dimensional convolutional refinement.

The central objective is to investigate how accurately a complete experimental velocity field can be recovered when only a sparse subset of spatial measurements is available.

Rather than treating reconstruction as a conventional image-generation problem, Butterfly approaches it as a scientific inverse problem involving spatial measurements, reduced-order representations, geometric information, and learned field reconstruction.

---

## 1. Scientific Problem

Experimental fluid measurements provide velocity information at a finite number of spatial locations. However, many fluid mechanics analyses require information about the complete flow field.

Reconstructing the full velocity field from sparse spatial observations is therefore an inverse problem.

Let the three-dimensional velocity field be represented as:

$$\mathbf{u}(x,y,z,t) = \begin{bmatrix} u(x,y,z,t) \\ v(x,y,z,t) \\ w(x,y,z,t) \end{bmatrix}$$

where \(u\), \(v\), and \(w\) represent the three velocity components.

Given measurements at a limited set of spatial locations, the objective is to estimate the velocity field over the entire spatial domain.

Butterfly investigates this problem through:

- Sparse spatial measurement and reconstruction.
- Classical reduced-order modeling using POD.
- Regularized Gappy POD reconstruction.
- Geometry-aware neural reconstruction.
- Reconstruction accuracy at unobserved spatial locations.
- Sensitivity to sensor placement and sensor count.
- Quantitative comparison between classical and neural approaches.

A key evaluation consideration is the distinction between observed and unobserved spatial locations. Since measurements are directly supplied at sensor locations, reconstruction error over unobserved locations provides a more meaningful measure of how well the model recovers missing flow information.

---

## 2. Experimental Dataset

Butterfly uses the `Case1_Gradient` configuration from the following publicly available experimental dataset.

**Dataset reference**

Ree, K., Hwang, J. H., & Song, M. (2026). *Volumetric PIV velocity fields for estimating the turbulent kinetic energy dissipation rate in a cylinder wake.* Mendeley Data, Version 1.

**DOI:** https://doi.org/10.17632/hvrnky8jcy.1

The dataset contains three-component volumetric Particle Image Velocimetry (PIV) measurements of a cylinder wake.

### Dataset characteristics

| Property | Value |
|---|---:|
| Original snapshots | 25,000 |
| Snapshots currently used | 24,000 |
| Spatial grid | 15 × 15 × 15 |
| Velocity components | 3 (u, v, w) |
| Features per snapshot | 10,125 |
| Sampling frequency | 200 Hz |
| Velocity scaling factor | 0.01 |
| Neural sensor configuration | 100 sensors |

Each snapshot contains three velocity components over a 15 × 15 × 15 spatial grid, resulting in 10,125 velocity values per snapshot.

The first 24,000 snapshots are currently used for the experiments. The remaining 1,000 snapshots from the original dataset are not included in the current experimental pipeline.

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

**Important evaluation scope:** This is a temporally held-out evaluation within one experimental configuration. It does not establish generalization to an independent experimental case, a different flow condition, or a separate measurement campaign.

### Dataset Attribution and License

The original dataset is distributed under the **Creative Commons Attribution 4.0 International (CC BY 4.0)** license.

- **Authors:** K. Ree, J. H. Hwang, and M. Song
- **Repository:** Mendeley Data, Version 1
- **DOI:** https://doi.org/10.17632/hvrnky8jcy.1
- **License:** [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/)

The original experimental dataset is **not redistributed** in this repository. Users must obtain the data directly from the original Mendeley Data record and comply with its license and attribution requirements.

The reconstruction models, preprocessing pipeline, neural architecture, experiments, and analyses in Butterfly are independently implemented. The dataset authors are acknowledged as the providers of the experimental data and should not be interpreted as authors or endorsers of this project.

---

## 3. Experimental Velocity Field

The project operates on volumetric experimental velocity measurements containing all three velocity components.

The following visualization illustrates the experimental velocity field used in the reconstruction experiments.

![Experimental velocity field](results/butterfly_exp_v_field.png)

---

## 4. Reconstruction Approaches

Butterfly investigates two approaches for recovering the complete velocity field from sparse spatial measurements.

### 4.1 Proper Orthogonal Decomposition

Proper Orthogonal Decomposition (POD) is used to obtain a reduced-order representation of the experimental velocity field.

The method identifies dominant spatial modes from the training data and represents the original high-dimensional field using a smaller set of modal coefficients.

A randomized POD basis is constructed using the training partition only. This prevents information from the validation and test partitions from entering the basis construction process.

### 4.2 Regularized Gappy POD

Gappy POD reconstructs the complete field using measurements available at a limited number of sensor locations.

The sparse observations are used to estimate the coefficients of the retained POD modes through a regularized least-squares formulation.

Ridge regularization is included to improve numerical stability when estimating modal coefficients from incomplete measurements.

The classical reconstruction experiments investigate:

- POD basis size and retained modes.
- Number of available spatial sensors.
- Sensitivity to sensor placement.
- Ridge regularization strength.
- Reconstruction error across the full field.
- Reconstruction error specifically at unobserved spatial locations.

### 4.3 Sensor Placement Robustness

Sensor placement can significantly influence reconstruction quality.

Butterfly investigates this sensitivity by evaluating different spatial sensor configurations and comparing reconstruction errors across multiple placement seeds.

These experiments help distinguish improvements caused by the reconstruction method from variations caused by the particular sensor arrangement.

The POD validation experiments include a 200-mode, 500-sensor configuration evaluated across five sensor-placement seeds.

| Metric | Result |
|---|---:|
| Mean unobserved-field RMSE | 0.115560 |
| Standard deviation | 0.003302 |
| POD modes | 200 |
| Number of sensors | 500 |
| Ridge regularization | 0.01 |
| Placement seeds | 5 |

These values belong to the POD validation experiment. They are not directly comparable with the 100-sensor neural test results presented later.

---

## 5. Neural Reconstruction Architecture

The neural reconstruction model is designed to recover a complete three-dimensional velocity field from sparse sensor measurements while incorporating the spatial geometry of the measurement locations.

The architecture consists of three principal stages.

### 5.1 Geometry-Aware Sensor Encoder

The sensor encoder processes the sparse measurements together with their spatial coordinates.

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
| Input sensor count | 100 |
| Output grid | 15 × 15 × 15 × 3 |

The model is implemented using PyTorch.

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

## 8. Three-Dimensional Reconstruction Visualization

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

## 9. Evaluation Methodology and Limitations

The evaluation is designed to compare classical and neural reconstruction under aligned test conditions.

The following controls are used:

1. Both methods are evaluated on the same held-out test partition.
2. Both methods use the same 100 spatial sensor locations.
3. The POD basis is constructed using training data only.
4. The neural model is trained using the training partition, with validation data used for model selection.
5. Reconstruction errors are evaluated over the complete field and separately over unobserved locations.
6. The representative visualization snapshot is selected using a defined median-error criterion.

### Current Scope

The current results establish a comparison within one experimental configuration, `Case1_Gradient`.

They do not yet establish:

- Generalization to independent experimental cases.
- Generalization to different cylinder-wake conditions.
- Robustness under measurement noise.
- Performance across different sensor counts and sensor configurations for the neural model.
- Physical consistency or conservation-law satisfaction beyond the reported reconstruction metrics.

These remain important directions for further investigation.

---

## 10. Repository Structure

```text
Butterfly/
│
├── artifacts/
│   └── neural/
│       └── best_model.pt              # Local model checkpoint; not tracked
│
├── dataset/
│   └── Case1_Gradient/                # Local experimental dataset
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
│   └── ...                             # Additional experiment outputs
│
├── src/
│   ├── data_loader.py
│   ├── metrics.py
│   ├── nn_dataset.py
│   ├── nn_model.py
│   ├── train_nn.py
│   ├── evaluate_nn.py
│   ├── visualize_comparison.py
│   └── pod.py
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

The original dataset, trained model checkpoint, and large generated per-snapshot evaluation output are not distributed through this repository.

---

## 11. Running the Project

### 11.1 Clone the Repository

```bash
git clone https://github.com/Abishe77/Butterfly.git
cd Butterfly
```

### 11.2 Prepare the Dataset

Download the original experimental dataset from its Mendeley Data record:

https://doi.org/10.17632/hvrnky8jcy.1

Place the extracted `Case1_Gradient` data under the local `dataset/` directory, following the layout expected by `src/data_loader.py`.

The dataset is not included in the Git repository.

### 11.3 Prepare the Python Environment

Create and activate a Python environment, then install the dependencies required by the source modules.

The neural training and evaluation pipeline uses PyTorch. The data-loading and numerical experiments also require the relevant scientific Python libraries. Three-dimensional visualization uses PyVista and VTK.

The exact dependency versions should be taken from the project's environment configuration, where available.

### 11.4 Run Neural Training

```bash
python -m src.train_nn
```

Training produces the neural checkpoint and training history in the local artifacts and results directories.

### 11.5 Run POD Experiments

The repository includes scripts for POD basis construction and related experiments.

```bash
python build_pod_basis.py
python run_pod_sweep.py
python run_pod_placement.py
python run_pod_regularization.py
```

Refer to each script for its configuration and data requirements.

### 11.6 Run Neural Evaluation and Visualization

The repository includes dedicated scripts for held-out test evaluation and three-dimensional comparison.

```bash
python -m src.evaluate_nn
python -m src.visualize_comparison
```

These workflows require the corresponding local dataset and model/POD artifacts to be available.

---

## 12. Research Status

| Component | Status |
|---|---|
| Experimental dataset loading | Complete |
| Chronological data partitioning | Complete |
| Randomized POD basis construction | Complete |
| Gappy POD reconstruction baseline | Complete |
| POD sensor placement experiments | Complete |
| POD regularization experiments | Complete |
| Neural dataset pipeline | Complete |
| Geometry-aware neural architecture | Complete |
| Neural model training (50 epochs) | Complete |
| Held-out neural test evaluation | Complete |
| Neural vs Gappy POD comparison | Complete |
| Three-dimensional reconstruction visualization | Complete |
| Neural sensor-count robustness | Future work |
| Neural sensor-placement robustness | Future work |
| Measurement-noise robustness | Future work |
| Independent experimental-case evaluation | Future work |
| Physical consistency analysis | Future work |

---

## 13. Future Directions

The current implementation establishes a baseline for sparse-sensor reconstruction of experimental three-dimensional flow fields.

Further work will investigate:

- **Sensor-count sensitivity:** How reconstruction accuracy changes as the number of available measurements decreases or increases.
- **Sensor-placement sensitivity:** Whether the neural model remains reliable under different spatial sensor configurations.
- **Measurement noise:** How realistic measurement uncertainty affects reconstruction performance.
- **Independent experimental cases:** Evaluation on additional experimental conditions to investigate generalization beyond the current dataset partition.
- **Physical consistency:** Further analysis of reconstructed flow structures and physically meaningful flow properties.
- **Classical versus learned reconstruction:** More extensive comparisons with reduced-order and other scientific reconstruction methods.

The long-term objective is to develop and evaluate reliable data-driven methods for recovering experimentally measured physical fields from sparse observations.

---

## 14. Acknowledgements and Licensing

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
**Repository:** https://github.com/Abishe77/Butterfly
