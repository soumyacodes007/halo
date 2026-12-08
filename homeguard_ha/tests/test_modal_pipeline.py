"""Unit tests for HomeGuard-HA Modal & cross-cloud resumable training pipeline."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from homeguard_ha.modal_train import modal_eval_app, modal_grpo_app
from homeguard_ha.modal_train.checkpoint_sync import (
    BudgetStopper,
    CheckpointSyncWatcher,
    download_checkpoint_from_hf,
    estimate_budget_wall_seconds,
    find_complete_checkpoints,
    is_complete_checkpoint,
    latest_complete_checkpoint,
    plan_hf_retention,
    prune_hf_checkpoints,
    upload_checkpoint_to_hf,
)
from homeguard_ha.modal_train.prepare_dataset import convert_jsonl, convert_row, prepare_all
from homeguard_ha.modal_train.resume_anywhere import (
    build_brev_resume_command,
    build_hf_jobs_resume_command,
    build_modal_resume_command,
)
from homeguard_ha.modal_train.run_config import EAGER_MAX_TRAIN_ROW_TOKENS, build_run_config
from homeguard_ha.models import TaskSpec

RAW_DATA_DIR = REPO_ROOT / "data" / "homeguard_v3"
CONFIG_PATH = REPO_ROOT / "homeguard_ha" / "modal_train" / "homeguard_gptoss_grpo.yaml"


def test_prepare_dataset_real_rows_roundtrip(tmp_path: Path) -> None:
    dev_in = RAW_DATA_DIR / "dev_probe.jsonl"
    train_in = RAW_DATA_DIR / "train_gptoss_2000.jsonl"
    assert dev_in.is_file(), f"Missing fixture {dev_in}"
    assert train_in.is_file(), f"Missing fixture {train_in}"

    meta = prepare_all(
        train_in=train_in,
        eval_in=dev_in,
        out_dir=tmp_path,
        max_train_rows=10,
        max_eval_rows=5,
    )
    assert meta["train"]["rows"] == 10
    assert meta["eval"]["rows"] == 5
    assert (tmp_path / "dataset_meta.json").is_file()

    train_lines = (tmp_path / "train_halo.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(train_lines) == 10
    for raw in train_lines:
        row = json.loads(raw)
        assert isinstance(row["prompt"], list)
        assert row["prompt"][0]["role"] == "user"
        assert isinstance(row["task_json"], str)
        spec = TaskSpec.model_validate(json.loads(row["task_json"]))
        assert spec.task_id


def test_prepare_dataset_rejects_empty_or_malformed(tmp_path: Path) -> None:
    empty_file = tmp_path / "empty.jsonl"
    empty_file.write_text("\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Zero rows"):
        convert_jsonl(empty_file, tmp_path / "out.jsonl")

    with pytest.raises(KeyError, match="prompt"):
        convert_row({"task": {"task_id": "x", "workflow": "control"}})


def test_halo_grpo_yaml_invariants() -> None:
    cfg: dict[str, Any] = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    assert cfg["model_name_or_path"] == "unsloth/gpt-oss-20b-BF16"
    assert cfg["environment_type"] == "homeguard_ha"
    assert cfg["max_turns"] == 12
    assert "max_turns" not in cfg["environment_kwargs"]
    assert cfg["reset_sinks"] is False
    assert cfg["use_chunked_grpo_logprobs"] is True
    assert cfg["routing_replay"] == "rollout"
    assert cfg["gradient_accumulation_steps"] % cfg["num_generations"] == 0
    assert cfg["save_only_model"] is False
    assert cfg["allow_optimizer_warm_restart"] is True
    assert cfg["rollout_server_configs"][0]["url"] == "http://127.0.0.1:8000"
    assert cfg["context_fields"] == ["task_json"]


def test_checkpoint_discovery_and_watcher_sync(tmp_path: Path) -> None:
    # Step 10 complete, Step 20 incomplete (no trainer_state.json), Step 30 complete
    ckpt10 = tmp_path / "checkpoint-10"
    ckpt10.mkdir()
    (ckpt10 / "trainer_state.json").write_text('{"global_step": 10}', encoding="utf-8")

    ckpt20 = tmp_path / "checkpoint-20"
    ckpt20.mkdir()
    (ckpt20 / "adapter_model.safetensors").write_bytes(b"partial")

    ckpt30 = tmp_path / "checkpoint-30"
    ckpt30.mkdir()
    (ckpt30 / "trainer_state.json").write_text('{"global_step": 30}', encoding="utf-8")

    assert is_complete_checkpoint(ckpt10)
    assert not is_complete_checkpoint(ckpt20)
    assert find_complete_checkpoints(tmp_path) == [(10, ckpt10), (30, ckpt30)]
    assert latest_complete_checkpoint(tmp_path) == (30, ckpt30)

    commits = 0
    uploaded: list[int] = []

    def _commit() -> None:
        nonlocal commits
        commits += 1

    pruned_after: list[int] = []

    def _upload(*, ckpt_dir: Path, repo_id: str, run_name: str, step: int, **_kw: Any) -> str:
        uploaded.append(step)
        return f"{repo_id}/runs/{run_name}/checkpoint-{step}"

    def _prune(**_kw: Any) -> list[str]:
        pruned_after.append(uploaded[-1])
        return []

    watcher = CheckpointSyncWatcher(
        output_dir=tmp_path,
        run_name="run1",
        hf_repo_id="user/repo",
        hf_token="hf_test_dummy",
        on_commit=_commit,
        upload_fn=_upload,
        prune_fn=_prune,
    )
    # Sync first time -> commits and uploads steps 10 & 30 once
    assert watcher.sync_once() == [10, 30]
    assert commits == 2
    assert uploaded == [10, 30]

    # Second scan is a no-op until ckpt20 gets its trainer_state.json
    assert watcher.sync_once() == []
    (ckpt20 / "trainer_state.json").write_text('{"global_step": 20}', encoding="utf-8")
    assert watcher.sync_once() == [20]
    assert uploaded == [10, 30, 20]
    # Pruning runs after every successful upload, never before it.
    assert pruned_after == [10, 30, 20]


def test_upload_and_download_checkpoint_mocked_hf(tmp_path: Path) -> None:
    ckpt = tmp_path / "src" / "checkpoint-40"
    ckpt.mkdir(parents=True)
    (ckpt / "trainer_state.json").write_text('{"global_step": 40}', encoding="utf-8")
    (ckpt / "adapter_config.json").write_text('{"r": 64}', encoding="utf-8")

    calls: dict[str, Any] = {}

    class FakeApi:
        def __init__(self, token: str) -> None:
            calls["token"] = token

        def create_repo(self, **kw: Any) -> None:
            calls["create_repo"] = kw

        def upload_folder(self, **kw: Any) -> None:
            calls["upload_folder"] = kw

        def upload_file(self, **kw: Any) -> None:
            calls["upload_file"] = kw

    with patch("huggingface_hub.HfApi", FakeApi):
        uri = upload_checkpoint_to_hf(
            ckpt_dir=ckpt,
            repo_id="user/homeguard-ckpts",
            run_name="run1",
            step=40,
            token="hf_dummy",
        )
    assert uri == "user/homeguard-ckpts/runs/run1/checkpoint-40"
    assert calls["upload_folder"]["path_in_repo"] == "runs/run1/checkpoint-40"
    assert calls["upload_file"]["path_in_repo"] == "runs/run1/latest_checkpoint.json"

    # Mock download flow
    manifest_file = tmp_path / "latest_checkpoint.json"
    manifest_file.write_text('{"latest_step": 40}', encoding="utf-8")

    def fake_snapshot_download(*, local_dir: str, **_kw: Any) -> str:
        target = Path(local_dir) / "runs" / "run1" / "checkpoint-40"
        target.mkdir(parents=True, exist_ok=True)
        (target / "trainer_state.json").write_text('{"global_step": 40}', encoding="utf-8")
        return local_dir

    with (
        patch("huggingface_hub.hf_hub_download", return_value=str(manifest_file)),
        patch("huggingface_hub.snapshot_download", fake_snapshot_download),
    ):
        restored = download_checkpoint_from_hf(
            repo_id="user/homeguard-ckpts",
            run_name="run1",
            dest_root=tmp_path / "dest",
            step="latest",
            token="hf_dummy",
        )
    assert restored == tmp_path / "dest" / "checkpoint-40"
    assert is_complete_checkpoint(restored)


def test_budget_estimation_and_dry_run(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    b200 = estimate_budget_wall_seconds(budget_usd=180.0, gpu_type="b200", num_gpus=2)
    h200 = estimate_budget_wall_seconds(budget_usd=180.0, gpu_type="h200", num_gpus=2)
    assert b200["hourly_cost_usd"] == pytest.approx(14.98)
    assert h200["max_train_seconds"] > b200["max_train_seconds"]

    with pytest.raises(ValueError, match="Unsupported gpu_type"):
        estimate_budget_wall_seconds(budget_usd=100.0, gpu_type="t4")

    # Test runtime config generation & dry-run entrypoint (0 GPU spend)
    cfg_path = modal_grpo_app._resolve_runtime_config(
        run_name="test-run",
        gpu_type="h200",
        max_steps=20,
        save_steps=10,
        grad_accum=16,
        learning_rate=3e-6,
        reasoning_effort="medium",
        attn_impl="eager",
        dataset_path="/mnt/halo/data/train_halo.jsonl",
        output_dir=tmp_path / "ckpt",
        config_path=tmp_path / "logs" / "runtime_config.yaml",
        report_to_wandb=False,
        wc_env_id="",
        wc_policy_ids="",
    )
    rendered = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    # Nothing lands in output_dir before training: Halo refuses a fresh run whose output_dir holds a file.
    assert not (tmp_path / "ckpt").exists()
    assert rendered["attn_implementation"] == "eager"
    assert rendered["max_train_row_tokens"] == EAGER_MAX_TRAIN_ROW_TOKENS
    assert rendered["report_to"] == "none"

    modal_grpo_app.main(gpu="b200", smoke=True, dry_run=True)
    out_grpo = json.loads(capsys.readouterr().out)
    assert out_grpo["smoke"] is True
    assert out_grpo["max_steps"] == 2
    assert out_grpo["budget_usd"] <= 12.0

    modal_eval_app.main(gpu="b200", mode="lora", step="latest", dry_run=True)
    out_eval = json.loads(capsys.readouterr().out)
    assert out_eval["gpu"] == "b200"
    assert out_eval["mode"] == "lora"


def test_resume_anywhere_command_builders() -> None:
    m_cmd = build_modal_resume_command(repo="u/r", run_name="run1", modal_profile="ddmpersonalworkspace")
    assert "ddmpersonalworkspace" in m_cmd
    assert "python -m modal run" in m_cmd
    assert "--resume hf" in m_cmd

    hf_cmd = build_hf_jobs_resume_command(repo="u/r", run_name="run1", hf_bucket="u/halo-runs")
    assert "--network-group" in hf_cmd
    # One trainer GPU, as on Modal, so the optimizer restores exactly; list fields never go on the CLI.
    assert "--nproc_per_node=1" in hf_cmd
    assert "--flavor h200 " in hf_cmd.split("# 2)")[1]
    assert "--rollout_server_configs=" not in hf_cmd
    assert "render-config --attn-impl eager" in hf_cmd
    assert "--resume_from_checkpoint=" in hf_cmd
    assert "--allow_optimizer_warm_restart=true" in hf_cmd

    brev_cmd = build_brev_resume_command(repo="u/r", run_name="run1", attn_impl="eager")
    assert "render-config --attn-impl eager" in brev_cmd
    assert "--resume_from_checkpoint=" in brev_cmd
    assert "launch_environmental.py" in brev_cmd
    assert isinstance(SimpleNamespace(x=1), SimpleNamespace)


def test_run_config_attention_cap_and_remote_server() -> None:
    fa4 = build_run_config(attn_impl="flash_attention_4", output_dir="/o")
    assert "max_train_row_tokens" not in fa4
    assert fa4["rollout_server_configs"][0]["group_host"] == "127.0.0.1"

    eager = build_run_config(attn_impl="eager", output_dir="/o", rollout_url="http://grpvllm:8000")
    assert eager["max_train_row_tokens"] == EAGER_MAX_TRAIN_ROW_TOKENS
    assert eager["rollout_server_configs"] == [{"url": "http://grpvllm:8000", "group_port": 51216}]


def test_training_settings_match_pilot() -> None:
    cfg: dict[str, Any] = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    assert cfg["gradient_accumulation_steps"] == 16
    assert cfg["learning_rate"] == pytest.approx(1e-5)
    assert cfg["max_steps"] == 200


def test_plan_hf_retention() -> None:
    strip, drop = plan_hf_retention(list(range(10, 110, 10)), keep_full=2, keep_every=50)
    assert strip == [50]
    assert drop == [10, 20, 30, 40, 60, 70, 80]
    assert plan_hf_retention([10, 20], keep_full=2, keep_every=50) == ([], [])
    assert plan_hf_retention([50, 60, 70], keep_full=1, keep_every=0) == ([], [50, 60])


def test_prune_hf_checkpoints_deletes_and_frees_storage() -> None:
    run = "runs/run1"
    files = [f"{run}/latest_checkpoint.json"]
    for step in (40, 50, 60, 70):
        files += [
            f"{run}/checkpoint-{step}/{name}"
            for name in (
                "trainer_state.json",
                "adapter_model.safetensors",
                "optimizer_shard_0.pt",
                "optimizer_meta.pt",
            )
        ]
    files.append("runs/other/checkpoint-10/optimizer_meta.pt")
    calls: dict[str, Any] = {}

    class FakeApi:
        def __init__(self, token: str) -> None:
            pass

        def list_repo_files(self, repo_id: str, **_kw: Any) -> list[str]:
            return files

        def create_commit(self, *, operations: list[Any], **_kw: Any) -> None:
            calls["deleted"] = sorted(op.path_in_repo for op in operations)

        def list_lfs_files(self, repo_id: str, **_kw: Any) -> list[SimpleNamespace]:
            return [SimpleNamespace(filename=f) for f in files if f.endswith((".pt", ".safetensors"))]

        def permanently_delete_lfs_files(self, repo_id: str, lfs: list[SimpleNamespace], **_kw: Any) -> None:
            calls["freed"] = sorted(f.filename for f in lfs)

    with patch("huggingface_hub.HfApi", FakeApi):
        removed = prune_hf_checkpoints(repo_id="u/r", run_name="run1", keep_full=2, keep_every=50, token="hf_x")
    expected = sorted(
        [f for f in files if f.startswith(f"{run}/checkpoint-40/")]
        + [f"{run}/checkpoint-50/optimizer_shard_0.pt", f"{run}/checkpoint-50/optimizer_meta.pt"]
    )
    assert sorted(removed) == expected
    assert calls["deleted"] == expected
    assert calls["freed"] == [f for f in expected if f.endswith((".pt", ".safetensors"))]


def test_budget_stopper_ends_at_checkpoint_or_hard_cap(tmp_path: Path) -> None:
    now = [0.0]

    def _checkpoint(step: int) -> None:
        d = tmp_path / f"checkpoint-{step}"
        d.mkdir()
        (d / "trainer_state.json").write_text(f'{{"global_step": {step}}}', encoding="utf-8")

    _checkpoint(10)
    stopper = BudgetStopper(
        output_dir=tmp_path,
        hard_deadline=1000.0,
        stop_window_seconds=300.0,
        clock=lambda: now[0],
        scan_interval_seconds=0,
    )
    assert stopper.check() is None  # before the window
    now[0] = 750.0
    assert stopper.check() is None  # window opens on checkpoint-10
    _checkpoint(20)
    now[0] = 760.0
    assert stopper.check() == "checkpoint"

    late = BudgetStopper(output_dir=tmp_path, hard_deadline=100.0, stop_window_seconds=10.0, clock=lambda: 100.0)
    assert late.check() == "hard_cap"
