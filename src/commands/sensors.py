
import typer

from typing import Annotated
from enum import Enum

from src.sensor_config import (
    create_sensor_config,
    save_sensor_config
)

from src.commands.auth import restore_active_session


sensors_app = typer.Typer(
    help="Configure and inspect sensor placements."
)


class PlacementStrategy(str, Enum):
    RANDOM = "random"
    UNIFORM = "uniform"


@sensors_app.command()
def configure(
    count: Annotated[
        int,
        typer.Option(
            min=1,
            max=3375,
            help="Number of sensors."
        )
    ] = 100,

    strategy: PlacementStrategy = typer.Option(
        PlacementStrategy.RANDOM,
        help="Sensor placement strategy."
    ),

    seed: int = typer.Option(
        42,
        min=0,
        help="Random seed for reproducible sensor placement."
    ),

    name: str = typer.Option(
        "Untitled_experiment",
        help="Name of the experiment."
    )
):
    # Authenticate before performing a protected operation.
    restore_active_session()

    config = create_sensor_config(
        name=name,
        count=count,
        strategy=strategy,
        seed=seed
    )

    save_sensor_config(config)

    print("Experiment configuration saved successfully!")
    print(config)
