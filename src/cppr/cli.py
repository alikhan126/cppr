"""CPPR Command Line Interface.

Entry point for the CPPR CLI application.
"""

import typer

app = typer.Typer(
    name="cppr",
    help="Code-Proximity Prioritized Replay for Continual Learning",
    add_completion=False,
)


@app.command()
def version() -> None:
    """Display the current version."""
    from cppr import __version__

    typer.echo(f"CPPR version {__version__}")


@app.command()
def download(
    repo: str = typer.Argument(..., help="Repository to download (e.g., kubernetes/kubernetes)"),
    output_dir: str = typer.Option("data/raw", help="Output directory for downloaded data"),
) -> None:
    """Download issue data from a GitHub repository."""
    typer.echo(f"Downloading issues from {repo} to {output_dir}")
    # TODO: Implement download logic
    typer.echo("Download functionality not yet implemented")


@app.command()
def train(
    config: str = typer.Option("configs/base.yaml", help="Path to configuration file"),
    experiment: str = typer.Option(None, help="Experiment config to overlay"),
) -> None:
    """Train a CPPR model."""
    typer.echo(f"Training with config: {config}")
    if experiment:
        typer.echo(f"Using experiment overlay: {experiment}")
    # TODO: Implement training logic
    typer.echo("Training functionality not yet implemented")


@app.command()
def evaluate(
    model_path: str = typer.Argument(..., help="Path to trained model"),
    data_path: str = typer.Option("data/processed", help="Path to evaluation data"),
) -> None:
    """Evaluate a trained CPPR model."""
    typer.echo(f"Evaluating model: {model_path} on data: {data_path}")
    # TODO: Implement evaluation logic
    typer.echo("Evaluation functionality not yet implemented")


if __name__ == "__main__":
    app()
