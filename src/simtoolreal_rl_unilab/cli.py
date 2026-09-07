"""Thin public CLI routes for the external SimToolReal package."""

from __future__ import annotations

import sys

from .entrypoints.train_sapg import main as _hydra_main


def train_main() -> None:
    """Route the training command to the native SAPG Hydra entry point."""
    _hydra_main()


def eval_main() -> None:
    """Route evaluation/playback without modifying the installed UniLab CLI."""
    if not any(argument.startswith("training.play_only=") for argument in sys.argv[1:]):
        sys.argv.append("training.play_only=true")
    _hydra_main()


__all__ = ["eval_main", "train_main"]
