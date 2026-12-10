import typer

metrics_app = typer.Typer(
    help="Evaluate reconstruction performance."
)

@metrics_app.command()
def evaluate():
    print("Evaluating reconstruction performance...")