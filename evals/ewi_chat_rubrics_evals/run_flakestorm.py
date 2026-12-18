"""Launcher: registers the custom metrics, then runs the normal flakestorm CLI.

Usage (same arguments as `flakestorm`): python run_flakestorm.py run -c flakestorm.yaml
"""

from custom_metrics import register_all

register_all()

from flakestorm.cli.main import app  # noqa: E402

if __name__ == "__main__":
    app()
