def get_dataset_metadata():

    metadata = {
        "name": "Case1_Gradient",
        "original_snapshots": 25000,
        "used_snapshots": 24000,
        "format": "MATLAB (.mat)",
        "grid_shape": (15, 15, 15),
        "velocity_components": ["u", "v", "w"],
        "features_per_snapshot": 10125,
        "sampling_frequency": "200 Hz",
        "spatial_spacing": "1 mm",
        "velocity_scale": 0.01,
        "license": "CC BY 4.0",
        "doi": "10.17632/hvrnky8jcy.1",
        "storage_bytes": 1954104209,
        "description": "Volumetric particle image velocimetry (PIV) measurements of a cylinder wake.",
"data_source": "Mendeley Data",
"authors": "Ree, K., Hwang, J. H., and Song, M.",
"publication": "Volumetric PIV velocity fields for estimating the turbulent kinetic energy dissipation rate in a cylinder wake.",
"version": "Version 1",
"data_institution": "Not specified in verified metadata",
"license_url": "https://creativecommons.org/licenses/by/4.0/",
"source_url": "https://doi.org/10.17632/hvrnky8jcy.1",

# temporal information
"train_snapshots": 16772,
"validation_snapshots": 3594,
"test_snapshots": 3594,
"temporal_gap": 20,
"excluded_snapshots": 40,
    }

    return metadata