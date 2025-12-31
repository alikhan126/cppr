"""CPPR Command Line Interface.

Entry point for the CPPR CLI application.
"""

import typer

app = typer.Typer(
    name="cppr",
    help="Code-Proximity Prioritized Replay for Continual Learning",
    add_completion=False,
)


@app.command()  # type: ignore[misc]
def version() -> None:
    """Display the current version."""
    from cppr import __version__

    typer.echo(f"CPPR version {__version__}")


@app.command()  # type: ignore[misc]
def download(
    repo: str = typer.Argument(
        "kubernetes/kubernetes", help="Repository to download (e.g., kubernetes/kubernetes)"
    ),
    output: str = typer.Option(
        "data/raw/kubernetes_issues.json", "--output", "-o", help="Output JSON file path"
    ),
    state: str = typer.Option("all", help="Issue state filter: open, closed, all"),
    limit: int | None = typer.Option(None, "--limit", "-n", help="Maximum issues to download"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Test mode: download first 100 only"),
    checkpoint_every: int = typer.Option(1000, help="Save checkpoint every N issues"),
) -> None:
    """Download issue data from a GitHub repository.

    Uses the GitHubIssuesScraper with automatic rate limiting,
    checkpoint/resume capability, and data validation.

    Examples:
        cppr download kubernetes/kubernetes
        cppr download --dry-run  # Test with 100 issues
        cppr download -n 1000    # Download 1000 issues
    """
    from cppr.data.scraper import GitHubIssuesScraper, ScraperConfig

    typer.echo(f"📥 Downloading issues from {repo}")

    config = ScraperConfig(checkpoint_interval=checkpoint_every)

    scraper = GitHubIssuesScraper(
        repo=repo,
        output_path=output,
        config=config,
        state=state,
    )

    try:
        issues = scraper.scrape_all_issues(dry_run=dry_run, limit=limit)
        typer.echo(f"✅ Downloaded {len(issues)} issues to {output}")
    except KeyboardInterrupt:
        typer.echo("\n⚠️ Download interrupted. Run again to resume from checkpoint.")


@app.command()  # type: ignore[misc]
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


@app.command()  # type: ignore[misc]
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
