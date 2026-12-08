"""Portable Halo Environmental GRPO launcher that registers `homeguard_ha` before running Halo.

Works identically on Modal, HF Jobs, NVIDIA Brev, or local `torchrun` without modifying `halo/` core.
Usage:
    torchrun --nproc_per_node=1 /workspace/homeguard_ha/modal_train/launch_environmental.py <config.yaml> [overrides...]
"""

from __future__ import annotations

import os
import runpy
import sys
from pathlib import Path


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def main() -> None:
    root = _repo_root()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    # Register HomeGuard-HA in Halo's registry after sys.path resolves the repo root.
    from homeguard_ha.halo_env import register_homeguard_environment  # noqa: PLC0415

    register_homeguard_environment("homeguard_ha")

    script_path = root / "scripts" / "training" / "grpo" / "environmental.py"
    if not script_path.is_file():
        raise FileNotFoundError(f"Halo environmental GRPO entrypoint not found at {script_path}")

    os.chdir(root)
    runpy.run_path(str(script_path), run_name="__main__")


if __name__ == "__main__":
    main()
