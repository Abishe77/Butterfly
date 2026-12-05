
import numpy as np
import torch
import pyvista as pv

from pathlib import Path

from src.evaluate_nn import (
    load_models,
    load_test_data,
    reconstruct_batch
)

from src.nn_dataset import SparseFlowDataset


PROJECT_ROOT = Path(__file__).resolve().parent.parent

TEST_INDEX = 722
SOURCE_SNAPSHOT = 21129

N_SENSORS = 100
SEED = 123

GRID_SIZE = 15
SLICE_INDEX = 7

OUTPUT_PATH = (
    PROJECT_ROOT
    / "results"
    / "neural"
    / "reconstruction_comparison_3d_t021129.png"
)

# Streamline integration
SEED_COORDINATES = [2.0, 5.0, 9.0, 12.0]
MAX_INTEGRATION_TIME = 2.0
MAX_STEPS = 1000


def create_velocity_grid(field):

    """
    Convert the Butterfly field into PyVista ImageData.

    Input:
        field: (z, x, y, 3)

    Components:
        u = x velocity
        v = y velocity
        w = z velocity

    The array is reordered to (z, y, x, component)
    because VTK ImageData stores x as the fastest
    varying coordinate.
    """

    field = np.asarray(field, dtype=np.float32)

    if field.shape != (15, 15, 15, 3):
        raise ValueError(
            f"Unexpected velocity field shape: {field.shape}"
        )

    vtk_field = field.transpose(0, 2, 1, 3)

    grid = pv.ImageData(
        dimensions=(GRID_SIZE, GRID_SIZE, GRID_SIZE),
        spacing=(1.0, 1.0, 1.0),
        origin=(0.0, 0.0, 0.0)
    )

    velocity = vtk_field.reshape(-1, 3)

    magnitude = np.linalg.norm(
        velocity,
        axis=1
    )

    grid.point_data["velocity"] = velocity
    grid.point_data["velocity_magnitude"] = magnitude

    grid.set_active_vectors("velocity")

    return grid


def create_streamline_seeds():

    """
    Generate the same 3D seed positions for every method.

    Seeds are distributed throughout the volume rather
    than assuming a particular cylinder orientation.
    """

    coordinates = SEED_COORDINATES

    seeds = np.array([
        [x, y, z]
        for x in coordinates
        for y in coordinates
        for z in coordinates
    ], dtype=np.float32)

    return pv.PolyData(seeds)


def generate_streamlines(grid, seeds):

    streamlines = grid.streamlines_from_source(
        seeds,
        vectors="velocity",
        integration_direction="both",
        max_length=MAX_INTEGRATION_TIME,
        max_steps=MAX_STEPS,
        initial_step_length=0.2,
        max_step_length=0.5,
        step_unit="cl"
    )

    return streamlines


def add_velocity_visualization(
    plotter,
    grid,
    streamlines,
    sensor_points,
    title,
    velocity_limit,
    show_colorbar=True
):

    # Orthogonal cross-sections through the volume.
    slices = grid.slice_orthogonal(
        x=SLICE_INDEX,
        y=SLICE_INDEX,
        z=SLICE_INDEX
    )

    plotter.add_mesh(
        slices,
        scalars="velocity_magnitude",
        cmap="turbo",
        clim=(0.0, velocity_limit),
        opacity=0.95,
        show_scalar_bar=show_colorbar,
        scalar_bar_args={
            "title": "Velocity magnitude",
            "vertical": True,
            "position_x": 0.84,
            "position_y": 0.15,
            "height": 0.65,
            "width": 0.10,
            "color": "white",
            "title_font_size": 15,
            "label_font_size": 13,
            "fmt": "%.3f"
        }
    )

    # Streamlines coloured by physical velocity magnitude.
    if streamlines.n_points > 0:

        plotter.add_mesh(
            streamlines,
            scalars="velocity_magnitude",
            cmap="turbo",
            clim=(0.0, velocity_limit),
            line_width=2.2,
            show_scalar_bar=False,
            render_lines_as_tubes=True
        )

    # Identical sensor locations in every panel.
    plotter.add_points(
        sensor_points,
        color="white",
        point_size=8,
        render_points_as_spheres=True
    )

    # Engineering-style outline.
    plotter.add_mesh(
        grid.outline(),
        color="#B8C7D9",
        line_width=1.0
    )

    plotter.add_text(
        title,
        position="upper_edge",
        font_size=17,
        color="white",
        font="arial"
    )

    plotter.show_bounds(
        grid="back",
        location="outer",
        all_edges=True,
        color="#AAB7C4",
        xtitle="X (mm)",
        ytitle="Y (mm)",
        ztitle="Z (mm)",
        font_size=14
    )

    plotter.add_axes(
        line_width=2,
        color="white"
    )


def main():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Device: {device}")
    print(f"Snapshot: t={SOURCE_SNAPSHOT:06d}")

    model, velocity_mean, velocity_std, pod = load_models(device)

    X_test = load_test_data()

    if not 0 <= TEST_INDEX < X_test.shape[1]:
        raise IndexError("Selected test index is invalid")

    dataset = SparseFlowDataset(
        X_test,
        velocity_mean=velocity_mean,
        velocity_std=velocity_std,
        n_sensors=N_SENSORS,
        training=False,
        seed=SEED
    )

    sensor_input, target, sensor_indices = dataset[TEST_INDEX]

    sensor_input = sensor_input.unsqueeze(0)
    target = target.unsqueeze(0)
    sensor_indices = sensor_indices.unsqueeze(0)

    print(f"Sensor count: {N_SENSORS}")
    print("Reconstructing fields...")

    original, neural_prediction, pod_prediction, indices = (
        reconstruct_batch(
            model,
            pod,
            sensor_input,
            target,
            sensor_indices,
            velocity_mean,
            velocity_std,
            device
        )
    )

    # Restore spatial ordering.
    ground_truth = original[0].reshape(
        GRID_SIZE, GRID_SIZE, GRID_SIZE, 3
    )

    gappy_pod = pod_prediction[0].reshape(
        GRID_SIZE, GRID_SIZE, GRID_SIZE, 3
    )

    neural = neural_prediction[0].reshape(
        GRID_SIZE, GRID_SIZE, GRID_SIZE, 3
    )

    print("Building 3D velocity grids...")

    fields = [
        ground_truth,
        gappy_pod,
        neural
    ]

    titles = [
        "GROUND TRUTH",
        "GAPPY POD",
        "NEURAL NETWORK"
    ]

    grids = [
        create_velocity_grid(field)
        for field in fields
    ]

    seeds = create_streamline_seeds()

    print(f"Streamline seed count: {seeds.n_points}")

    streamlines = []

    for title, grid in zip(titles, grids):

        print(f"Generating streamlines: {title}")

        lines = generate_streamlines(
            grid,
            seeds
        )

        streamlines.append(lines)

        print(
            f"  Streamline points: {lines.n_points}"
        )

    ground_truth_magnitude = np.linalg.norm(
        ground_truth,
        axis=-1
    )

    velocity_limit = float(
        np.max(ground_truth_magnitude)
    )

    if velocity_limit <= 0:
        raise ValueError("Ground-truth velocity magnitude is zero")

    print(
        f"Shared velocity colour range: "
        f"0 to {velocity_limit:.6f}"
    )

    sensor_z, sensor_x, sensor_y = np.unravel_index(
        indices[0],
        (GRID_SIZE, GRID_SIZE, GRID_SIZE)
    )

    sensor_points = pv.PolyData(
        np.column_stack([
            sensor_x,
            sensor_y,
            sensor_z
        ]).astype(np.float32)
    )

    plotter = pv.Plotter(
        shape=(1, 3),
        window_size=(2400, 950),
        off_screen=True,
        border=False
    )

    plotter.set_background("#101820")

    for i in range(3):

        plotter.subplot(0, i)

        add_velocity_visualization(
            plotter=plotter,
            grid=grids[i],
            streamlines=streamlines[i],
            sensor_points=sensor_points,
            title=titles[i],
            velocity_limit=velocity_limit,
            show_colorbar=(i == 2)
        )

        plotter.view_isometric()

    # Synchronize camera orientation across all panels.
    plotter.link_views()

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\nRendering comparison...")

    plotter.screenshot(
        str(OUTPUT_PATH),
        return_img=False
    )

    plotter.close()

    print("\n3D CFD-style visualization completed.")
    print(f"Output: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
