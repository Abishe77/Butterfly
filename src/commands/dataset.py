
import typer
import numpy as np
from typing import Annotated
from enum import Enum
from rich.table import Table
from rich import print as rprint
from src.dataset_metadata import get_dataset_metadata
from src.data_loader import load_snapshot, load_dataset

class ReconstructionMethod(str, Enum):
    pod = "pod"
    neural = "neural"


dataset_app = typer.Typer(
    help="Explore and inspect experimental datasets."
)

@dataset_app.command()
def explore(
    name: str = typer.Argument("Case1_Gradient"),
    start: Annotated[int, typer.Option(min=1, help="First snapshot index.")] = 1,
    end: Annotated[int, typer.Option(min=1, help="Last snapshot index.")] = 100,
    format: str = "mat",
    method: ReconstructionMethod = ReconstructionMethod.pod
):
    # validate snapshot range
    if end < start:
        raise typer.BadParameter(
            "End snapshot must be greater than or equal to start snapshot."
        )

    if start > 25000 or end > 25000:
        raise typer.BadParameter("Snapshot range must not exceed the available 25000 snapshots.")

    # calculate number of snapshots to load
    limit = end - start + 1

    # load selected snapshots for inspection
    dataset = load_dataset(limit, name, start_index=start)

    # restore spatial dimensions
    dataset = dataset.T.reshape(
        limit, 15, 15, 15, 3
    ).transpose(1, 2, 3, 4, 0)

    # separate velocity components
    u = dataset[:, :, :, 0, :]
    v = dataset[:, :, :, 1, :]
    w = dataset[:, :, :, 2, :]

    # calculating velocity statistics
    u_min = np.min(u)
    u_max = np.max(u)
    u_mean = np.mean(u)
    u_var = np.var(u)
    u_std = np.std(u)

    v_min = np.min(v)
    v_max = np.max(v)
    v_mean = np.mean(v)
    v_var = np.var(v)
    v_std = np.std(v)

    w_min = np.min(w)
    w_max = np.max(w)
    w_mean = np.mean(w)
    w_var = np.var(w)
    w_std = np.std(w)

    # creating velocity table
    table = Table(
        title="[bold bright_cyan]Velocity Statistics[/bold bright_cyan]",
        border_style="bright_blue",
        header_style="bold white",
        title_justify="center"
    )

    table.add_column("Component", style="bold bright_cyan")
    table.add_column("Minimum", style="white", justify="right")
    table.add_column("Maximum", style="white", justify="right")
    table.add_column("Mean", style="bright_green", justify="right")
    table.add_column("Variance", style="bright_yellow", justify="right")
    table.add_column("Std Dev", style="bright_yellow", justify="right")

    # adding velocity statistics to the table
    table.add_row(
        "u",
        f"{u_min:.6f}",
        f"{u_max:.6f}",
        f"{u_mean:.6f}",
        f"{u_var:.6f}",
        f"{u_std:.6f}"
    )

    table.add_row(
        "v",
        f"{v_min:.6f}",
        f"{v_max:.6f}",
        f"{v_mean:.6f}",
        f"{v_var:.6f}",
        f"{v_std:.6f}"
    )

    table.add_row(
        "w",
        f"{w_min:.6f}",
        f"{w_max:.6f}",
        f"{w_mean:.6f}",
        f"{w_var:.6f}",
        f"{w_std:.6f}"
    )

    # display velocity statistics
    rprint(table)

    # display snapshot information
    print(f"\nExploring dataset: {name}")
    print(f"Snapshot range: {start} - {end}")
    print(f"Snapshots loaded: {limit}")
    print(f"Dataset shape: {dataset.shape}")
    print(f"Data type: {dataset.dtype}")
    print(f"Total values: {dataset.size}")
    print(f"Contains NaN: {np.isnan(dataset).any()}")
    print(f"Contains Inf: {np.isinf(dataset).any()}")


@dataset_app.command()
def info():
    metadata = get_dataset_metadata()
    table = Table(title="Dataset Information")

    table.add_column("Property", style="cyan")
    table.add_column("Value", style="green")

    # general information
    table.add_row("GENERAL INFORMATION", "", style="bold magenta")
    table.add_row("Dataset name", metadata["name"])
    table.add_row("Original snapshots", str(metadata["original_snapshots"]))
    table.add_row("Snapshots used", str(metadata["used_snapshots"]))
    table.add_row("File format", metadata["format"])
    table.add_row("Total storage", f'{metadata["storage_bytes"] / (1024**3):.2f} GiB')
    table.add_section()

    # spatial information
    table.add_row("SPATIAL INFORMATION", "", style="bold magenta")
    table.add_row("Grid dimensions", " × ".join(map(str, metadata["grid_shape"])))
    table.add_row("Velocity components", ", ".join(metadata["velocity_components"]))
    table.add_row("Features per snapshot", str(metadata["features_per_snapshot"]))
    table.add_row("Spatial spacing", metadata["spatial_spacing"])
    table.add_section()

    # measurement information
    table.add_row("MEASUREMENT INFORMATION", "", style="bold magenta")
    table.add_row("Sampling frequency", metadata["sampling_frequency"])
    table.add_row("Velocity scale", str(metadata["velocity_scale"]))
    table.add_section()

    # temporal information
    table.add_row("TEMPORAL INFORMATION", "", style="bold magenta")
    table.add_row("Training snapshots", str(metadata["train_snapshots"]))
    table.add_row("Validation snapshots", str(metadata["validation_snapshots"]))
    table.add_row("Testing snapshots", str(metadata["test_snapshots"]))
    table.add_row("Gap between partitions", f'{metadata["temporal_gap"]} snapshots')
    table.add_row("Excluded snapshots", str(metadata["excluded_snapshots"]))
    table.add_section()

    # provenance and licensing
    table.add_row("PROVENANCE & LICENSING", "", style="bold magenta")
    table.add_row("Original authors", metadata["authors"])
    table.add_row("Publication", metadata["publication"])
    table.add_row("Data source", metadata["data_source"])
    table.add_row("Dataset version", metadata["version"])
    table.add_row("Institution", metadata["data_institution"])
    table.add_row("License", metadata["license"])
    table.add_row("License URL", metadata["license_url"])
    table.add_row("DOI", metadata["doi"])
    table.add_row("Source URL", metadata["source_url"])
    table.add_row("Description", metadata["description"])

    rprint(table)
