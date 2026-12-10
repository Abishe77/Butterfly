
import typer

from src.commands.dataset import dataset_app
from src.commands.metrics import metrics_app
from src.commands.sensors import sensors_app
from src.commands.users import users_app

from src.commands.auth import login, logout, restore_active_session


app = typer.Typer(
    invoke_without_command=True,
    help="A scientific sparse-sensor inverse reconstruction lab."
)


# Register command groups
app.add_typer(dataset_app, name="dataset")
app.add_typer(metrics_app, name="metrics")
app.add_typer(sensors_app, name="sensors")
app.add_typer(users_app, name="users")


# Register authentication commands
app.command(name="login")(login)
app.command(name="logout")(logout)


@app.callback()
def main(ctx: typer.Context):
    if ctx.invoked_subcommand is None:
        print("Welcome to Butterfly!")


@app.command()
def reconstruct(
    save: bool = typer.Option(
        False,
        help="Save reconstruction results to disk."
    )
):
    # Reconstruction is a protected operation.
    restore_active_session()

    print(f"Save results: {save}")


if __name__ == "__main__":
    app()
