"""Renders the HomeGuard-HA GRPO run YAML for one machine from `homeguard_gptoss_grpo.yaml`.

Modal-free, so Modal, HF Jobs and Brev write the same config: the attention kernel the GPU carries sinks
with, the row cap eager attention needs, and the rollout server address.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

BASE_CONFIG_PATH = Path(__file__).resolve().parent / "homeguard_gptoss_grpo.yaml"
# Eager attention holds each row's full L x L score matrix; the pilot trained on Hopper at this cap.
EAGER_MAX_TRAIN_ROW_TOKENS = 10240


def resolve_attn_implementation(gpu_type: str) -> str:
    """FA4 carries gpt-oss's live sinks on Blackwell; Hopper's FA3 build does not, so it runs eager."""
    return "flash_attention_4" if gpu_type.strip().lower() == "b200" else "eager"


def build_run_config(*, attn_impl: str, output_dir: str, rollout_url: str | None = None) -> dict[str, Any]:
    """Return the base config with this machine's attention, row cap, output dir and (if given) rollout URL.

    A remote `rollout_url` drops the base entry's loopback `group_host`, which only a same-machine server dials.
    """
    cfg: dict[str, Any] = yaml.safe_load(BASE_CONFIG_PATH.read_text(encoding="utf-8"))
    cfg["attn_implementation"] = attn_impl
    if attn_impl == "eager":
        cfg["max_train_row_tokens"] = EAGER_MAX_TRAIN_ROW_TOKENS
    cfg["output_dir"] = output_dir
    if rollout_url is not None:
        server = {k: v for k, v in cfg["rollout_server_configs"][0].items() if k != "group_host"}
        cfg["rollout_server_configs"] = [{**server, "url": rollout_url}]
    return cfg


def write_run_config(cfg: dict[str, Any], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return path
