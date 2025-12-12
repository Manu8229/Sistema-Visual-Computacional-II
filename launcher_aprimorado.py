"""Entry-point for the new GradientY autoencoder pipeline."""

from __future__ import annotations

from gradient_autoencoder_system import main as pipeline_main


def run() -> None:
    """Delegate execution to the GradientY autoencoder CLI."""

    pipeline_main()


if __name__ == "__main__":
    run()