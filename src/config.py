"""Load the project configuration from config.yaml."""

from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_config(path=PROJECT_ROOT / "config.yaml"):
    """Return the configuration as a dict, with every path made absolute.

    Absolute paths let scripts, notebooks and tests share the same settings
    whatever folder they are started from.
    """
    with open(path, encoding="utf-8") as file:
        config = yaml.safe_load(file)
    config["paths"] = {
        name: PROJECT_ROOT / relative for name, relative in config["paths"].items()
    }
    return config
