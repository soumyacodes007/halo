"""Cross-cloud checkpoint discovery, budget caps, and Hugging Face Hub sync/resume helpers.

Zero Modal imports so this module can run cleanly inside Modal, Hugging Face Jobs,
NVIDIA Brev, or local unit tests.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import threading
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_CHECKPOINT_RE = re.compile(r"^checkpoint-(\d+)$")

# Verified Modal GPU rates ($/GPU-hr, on-demand pricing)
GPU_HOURLY_USD: dict[str, float] = {
    "b200": 7.49,
    "h200": 4.99,
    "h100": 4.29,
}


def estimate_budget_wall_seconds(
    *,
    budget_usd: float,
    gpu_type: str,
    num_gpus: int = 2,
    grace_seconds: int = 600,
    min_wall_seconds: int = 120,
) -> dict[str, Any]:
    """Compute safe max training wall-clock seconds from a dollar budget and GPU rate."""
    if budget_usd <= 0:
        raise ValueError(f"budget_usd must be positive, got {budget_usd}")
    if num_gpus < 1:
        raise ValueError(f"num_gpus must be >= 1, got {num_gpus}")
    key = gpu_type.strip().lower()
    if key not in GPU_HOURLY_USD:
        raise ValueError(f"Unsupported gpu_type {gpu_type!r}; choose from {sorted(GPU_HOURLY_USD)}")

    hourly_cost = GPU_HOURLY_USD[key] * num_gpus
    raw_seconds = int((budget_usd / hourly_cost) * 3600)
    usable_grace = min(grace_seconds, max(0, raw_seconds // 5))
    max_train_seconds = max(min_wall_seconds, raw_seconds - usable_grace)
    container_timeout_seconds = max(max_train_seconds + max(300, usable_grace), min_wall_seconds + 300)
    return {
        "gpu_type": key,
        "num_gpus": num_gpus,
        "hourly_cost_usd": round(hourly_cost, 4),
        "budget_usd": round(budget_usd, 2),
        "raw_budget_seconds": raw_seconds,
        "grace_seconds": usable_grace,
        "max_train_seconds": max_train_seconds,
        "container_timeout_seconds": container_timeout_seconds,
    }


def is_complete_checkpoint(ckpt_dir: Path) -> bool:
    """Return True iff `ckpt_dir` is a complete Halo checkpoint with valid `trainer_state.json`."""
    state_file = ckpt_dir / "trainer_state.json"
    if not ckpt_dir.is_dir() or not state_file.is_file():
        return False
    try:
        data = json.loads(state_file.read_text(encoding="utf-8"))
        return isinstance(data, dict) and ("global_step" in data or len(data) > 0)
    except (OSError, ValueError):
        return False


def find_complete_checkpoints(output_dir: Path) -> list[tuple[int, Path]]:
    """Return ascending-step `(step, path)` pairs for every complete checkpoint in `output_dir`."""
    if not output_dir.is_dir():
        return []
    found: list[tuple[int, Path]] = []
    for entry in output_dir.iterdir():
        match = _CHECKPOINT_RE.match(entry.name)
        if not match or not entry.is_dir():
            continue
        if is_complete_checkpoint(entry):
            found.append((int(match.group(1)), entry))
    found.sort(key=lambda item: item[0])
    return found


def latest_complete_checkpoint(output_dir: Path) -> tuple[int, Path] | None:
    """Return `(step, path)` for the newest complete checkpoint, or None if none exist."""
    complete = find_complete_checkpoints(output_dir)
    return complete[-1] if complete else None


def resolve_hf_token(token: str | None = None) -> str:
    """Resolve an HF token from explicit argument or environment without logging its value."""
    resolved = token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not resolved:
        raise RuntimeError("HF_TOKEN is not set. Attach `huggingface-secret` on Modal or export HF_TOKEN.")
    return resolved


def upload_checkpoint_to_hf(
    *,
    ckpt_dir: Path,
    repo_id: str,
    run_name: str,
    step: int,
    metadata: dict[str, Any] | None = None,
    token: str | None = None,
    private: bool = True,
    repo_type: str = "model",
) -> str:
    """Upload a completed Halo `checkpoint-<step>` directory and update `latest_checkpoint.json`."""
    if not is_complete_checkpoint(ckpt_dir):
        raise ValueError(f"Refusing to upload incomplete checkpoint at {ckpt_dir} (missing valid trainer_state.json)")

    from huggingface_hub import HfApi  # noqa: PLC0415  (optional on thin environments)

    api = HfApi(token=resolve_hf_token(token))
    api.create_repo(repo_id=repo_id, repo_type=repo_type, private=private, exist_ok=True)

    path_in_repo = f"runs/{run_name}/checkpoint-{step}"
    api.upload_folder(
        folder_path=str(ckpt_dir),
        repo_id=repo_id,
        repo_type=repo_type,
        path_in_repo=path_in_repo,
        commit_message=f"Sync {run_name} checkpoint-{step}",
    )

    manifest = {
        "run_name": run_name,
        "latest_step": step,
        "path_in_repo": path_in_repo,
        "updated_at": datetime.now(UTC).isoformat(),
        **(metadata or {}),
    }
    manifest_bytes = json.dumps(manifest, indent=2).encode("utf-8")
    api.upload_file(
        path_or_fileobj=manifest_bytes,
        path_in_repo=f"runs/{run_name}/latest_checkpoint.json",
        repo_id=repo_id,
        repo_type=repo_type,
        commit_message=f"Update latest_checkpoint.json -> step {step}",
    )
    return f"{repo_id}/{path_in_repo}"


def download_checkpoint_from_hf(
    *,
    repo_id: str,
    run_name: str,
    dest_root: Path,
    step: int | str = "latest",
    token: str | None = None,
    repo_type: str = "model",
) -> Path:
    """Download a previously synced Halo checkpoint from HF Hub and return the local checkpoint dir."""
    from huggingface_hub import hf_hub_download, snapshot_download  # noqa: PLC0415

    tok = token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    resolved_step: int
    if str(step).lower() == "latest":
        manifest_path = hf_hub_download(
            repo_id=repo_id,
            repo_type=repo_type,
            filename=f"runs/{run_name}/latest_checkpoint.json",
            token=tok,
        )
        manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        resolved_step = int(manifest["latest_step"])
    else:
        resolved_step = int(step)

    subpath = f"runs/{run_name}/checkpoint-{resolved_step}"
    dest_root.mkdir(parents=True, exist_ok=True)
    # Download matching files into a staging folder under dest_root, then locate the extracted dir cleanly.
    stage_dir = dest_root / "_hf_download"
    stage_dir.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=repo_id,
        repo_type=repo_type,
        allow_patterns=[f"{subpath}/*"],
        local_dir=str(stage_dir),
        token=tok,
    )
    downloaded_dir = stage_dir / subpath
    if not is_complete_checkpoint(downloaded_dir):
        raise FileNotFoundError(
            f"Downloaded checkpoint at {downloaded_dir} is missing valid trainer_state.json (incomplete upload?)"
        )

    final_dir = dest_root / f"checkpoint-{resolved_step}"
    if final_dir.exists():
        # Replace stale local copy cleanly only after verified download succeeded.
        shutil.rmtree(final_dir)
    downloaded_dir.replace(final_dir)
    return final_dir


def plan_hf_retention(steps: list[int], *, keep_full: int, keep_every: int) -> tuple[list[int], list[int]]:
    """Split hub checkpoints older than the newest `keep_full` into (strip optimizer, delete whole).

    A step on a multiple of `keep_every` (`0` = none) keeps its weights for evals and later warm restarts; the
    rest go. The newest `keep_full` keep their optimizer state, so an exact resume can start from them.
    """
    older = sorted(steps)[: max(0, len(steps) - keep_full)]
    keep_weights = [s for s in older if keep_every > 0 and s % keep_every == 0]
    return keep_weights, [s for s in older if s not in keep_weights]


def prune_hf_checkpoints(
    *,
    repo_id: str,
    run_name: str,
    keep_full: int,
    keep_every: int,
    token: str | None = None,
    repo_type: str = "model",
) -> list[str]:
    """Apply `plan_hf_retention` to the hub run and free the LFS storage of what it removed.

    Deleting a file only drops it from the head commit; its LFS object keeps counting against the storage quota
    until it is deleted permanently. Returns the removed paths.
    """
    from huggingface_hub import CommitOperationDelete, HfApi  # noqa: PLC0415

    api = HfApi(token=resolve_hf_token(token))
    prefix = f"runs/{run_name}/"
    files = [f for f in api.list_repo_files(repo_id, repo_type=repo_type) if f.startswith(prefix)]
    steps = sorted({int(m.group(1)) for f in files if (m := re.match(rf"{re.escape(prefix)}checkpoint-(\d+)/", f))})
    strip, drop = plan_hf_retention(steps, keep_full=keep_full, keep_every=keep_every)
    doomed = [
        f
        for f in files
        if any(f.startswith(f"{prefix}checkpoint-{s}/") for s in drop)
        or any(f.startswith(f"{prefix}checkpoint-{s}/optimizer") for s in strip)
    ]
    if not doomed:
        return []
    api.create_commit(
        repo_id=repo_id,
        repo_type=repo_type,
        operations=[CommitOperationDelete(path_in_repo=f) for f in doomed],
        commit_message=f"Prune {run_name}: drop optimizer state of {strip}, delete checkpoints {drop}",
    )
    doomed_set = set(doomed)
    lfs = [f for f in api.list_lfs_files(repo_id, repo_type=repo_type) if f.filename in doomed_set]
    if lfs:
        api.permanently_delete_lfs_files(repo_id, lfs, repo_type=repo_type)
    return doomed


class BudgetStopper:
    """Decides when a budget-capped run stops: at the first checkpoint completed in the last `stop_window_seconds`
    before the hard deadline (nothing trained is lost), else at the hard deadline."""

    def __init__(
        self,
        *,
        output_dir: Path,
        hard_deadline: float,
        stop_window_seconds: float,
        clock: Callable[[], float] | None = None,
        scan_interval_seconds: float = 15.0,
    ) -> None:
        self.output_dir = output_dir
        self.hard_deadline = hard_deadline
        self.soft_deadline = hard_deadline - stop_window_seconds
        self._clock = clock or time.monotonic
        self._scan_interval = scan_interval_seconds
        self._last_scan = float("-inf")
        # Newest complete step when the window opened; a newer one ends the run.
        self._window_start_step: int | None = None

    def check(self) -> str | None:
        """Return why to stop now (`"checkpoint"` or `"hard_cap"`), or None to keep training."""
        now = self._clock()
        if now >= self.hard_deadline:
            return "hard_cap"
        if now < self.soft_deadline or now - self._last_scan < self._scan_interval:
            return None
        self._last_scan = now
        latest = latest_complete_checkpoint(self.output_dir)
        step = latest[0] if latest else -1
        if self._window_start_step is None:
            self._window_start_step = step
            return None
        return "checkpoint" if step > self._window_start_step else None


class CheckpointSyncWatcher:
    """Background watcher that commits Modal Volumes and uploads completed checkpoints to HF Hub."""

    def __init__(
        self,
        *,
        output_dir: Path,
        run_name: str,
        hf_repo_id: str | None = None,
        hf_token: str | None = None,
        poll_interval_seconds: float = 15.0,
        on_commit: Callable[[], None] | None = None,
        upload_fn: Callable[..., str] | None = None,
        metadata: dict[str, Any] | None = None,
        hf_keep_full: int = 2,
        hf_keep_every: int = 50,
        prune_fn: Callable[..., list[str]] | None = None,
    ) -> None:
        self.output_dir = output_dir
        self.run_name = run_name
        self.hf_repo_id = hf_repo_id
        self.hf_token = hf_token
        self.poll_interval_seconds = poll_interval_seconds
        self.on_commit = on_commit
        self.upload_fn = upload_fn or upload_checkpoint_to_hf
        self.metadata = metadata or {}
        self.hf_keep_full = hf_keep_full
        self.hf_keep_every = hf_keep_every
        self.prune_fn = prune_fn or prune_hf_checkpoints

        # Pre-seed already-present checkpoints only on commit tracking, or re-sync missing HF uploads safely.
        self.synced_steps: list[int] = []
        self._seen_steps: set[int] = set()
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self.errors: list[str] = []

    def seed_existing(self) -> list[int]:
        """Mark already-on-disk checkpoints before training starts so stale steps are not re-uploaded unless needed."""
        with self._lock:
            existing = [step for step, _ in find_complete_checkpoints(self.output_dir)]
            self._seen_steps.update(existing)
            return existing

    def sync_once(self) -> list[int]:
        """Scan `output_dir`, commit volume & upload any newly completed checkpoints."""
        newly_synced: list[int] = []
        with self._lock:
            for step, ckpt_path in find_complete_checkpoints(self.output_dir):
                if step in self._seen_steps:
                    continue
                logger.info("Detected completed checkpoint-%d at %s", step, ckpt_path)
                if self.on_commit is not None:
                    try:
                        self.on_commit()
                    except Exception as exc:
                        msg = f"Volume commit failed on step {step}: {exc}"
                        logger.warning(msg)
                        self.errors.append(msg)

                if self.hf_repo_id:
                    try:
                        dest = self.upload_fn(
                            ckpt_dir=ckpt_path,
                            repo_id=self.hf_repo_id,
                            run_name=self.run_name,
                            step=step,
                            metadata=self.metadata,
                            token=self.hf_token,
                        )
                        logger.info("Synced checkpoint-%d to HF Hub: %s", step, dest)
                    except Exception as exc:
                        msg = f"HF upload failed for checkpoint-{step}: {exc}"
                        logger.warning(msg)
                        self.errors.append(msg)
                        continue
                    try:
                        removed = self.prune_fn(
                            repo_id=self.hf_repo_id,
                            run_name=self.run_name,
                            keep_full=self.hf_keep_full,
                            keep_every=self.hf_keep_every,
                            token=self.hf_token,
                        )
                        if removed:
                            logger.info("Pruned %d older checkpoint files from HF Hub", len(removed))
                    except Exception as exc:
                        msg = f"HF prune failed after checkpoint-{step}: {exc}"
                        logger.warning(msg)
                        self.errors.append(msg)

                self._seen_steps.add(step)
                self.synced_steps.append(step)
                newly_synced.append(step)
        return newly_synced

    def start(self) -> None:
        """Start daemon watcher thread."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._thread = threading.Thread(target=self._run_loop, name="checkpoint-sync-watcher", daemon=True)
        self._thread.start()

    def _run_loop(self) -> None:
        while not self._stop_event.wait(self.poll_interval_seconds):
            self.sync_once()

    def stop_and_flush(self) -> list[int]:
        """Stop watcher thread cleanly and perform one final blocking sync pass."""
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=30.0)
        return self.sync_once()
