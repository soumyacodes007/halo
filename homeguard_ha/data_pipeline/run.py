"""Build verified HomeGuard-HA splits: generate, paraphrase, re-verify each batch, then merge shards with a manifest.

`build --paraphrase none|mock|api` writes one shard; `export`/`export-judge` write requests for an offline batch whose
answers `build --answers/--verdicts` imports; `merge` joins shards, checks train/eval separation, writes manifest.json.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import functools
import hashlib
import json
import logging
import random
import re
import subprocess
import threading
from collections import Counter
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import MappingProxyType
from typing import Any

import yaml

from ..gen_ha_dataset import GENERATOR_VERSION, HA_VERSION, generate_split, write_jsonl
from ..models import TaskSpec
from ..verify_dataset import check_train_eval_separation, load_tasks_jsonl, verify_dataset
from .backends import FamilyConfig, Paraphraser, build_paraphraser, read_records
from .prompts import PROMPTS, build_judge_request, build_request, prompt_sha
from .rewrite import RewriteOutcome, build_rewrite

logger = logging.getLogger(__name__)

DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / "configs" / "paraphrase.yaml"
OFFLINE_TAG = "offline-none"
MOCK_LABEL_PREFIX = "mock-"
EVAL_SPLITS = ("eval_locked", "unseen")
MAX_JACCARD = 0.55
SAMPLE_SIZE = 100
SAMPLE_SEED_OFFSET = 777
_RE_ERR_ID = re.compile(r"^\[([^\]]+)\]")
_ERROR_CHARS = 300
# Errors a paraphraser or judge call raises for a bad reply or an unreachable endpoint; the row keeps its original.
_CALL_ERRORS = (ValueError, RuntimeError, OSError)


@dataclasses.dataclass(frozen=True)
class SplitSpec:
    """Seed range and output file of one split."""

    base_seed: int
    count: int
    file: str


SPLITS = MappingProxyType(
    {
        "train": SplitSpec(1000, 4600, "train_pool.jsonl"),
        "dev_probe": SplitSpec(6000, 150, "dev_probe.jsonl"),
        "eval_locked": SplitSpec(9000, 400, "eval_locked.jsonl"),
        "unseen": SplitSpec(9500, 60, "unseen_patterns.jsonl"),
    }
)


@dataclasses.dataclass
class FamilyPlan:
    """Families from the config, which one paraphrases each split, and which one judges it (if any)."""

    families: dict[str, FamilyConfig]
    split_family: dict[str, str]
    split_judge: dict[str, str]

    def paraphraser(self, split: str) -> FamilyConfig:
        return self.families[self.split_family[split]]

    def judge(self, split: str) -> FamilyConfig | None:
        name = self.split_judge.get(split)
        return self.families[name] if name else None


def build_family_plan(path: Path, mode: str, answers: Path | None = None, verdicts: Path | None = None) -> FamilyPlan:
    """The config's family plan; refuses a config where train and eval share a paraphrasing family or prompt."""
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    families: dict[str, FamilyConfig] = {}
    for name, spec in cfg["families"].items():
        spec = dict(spec)
        if spec.get("backend") == "import":
            src = verdicts if str(spec.get("prompt_id", "")).startswith("J") else answers
            if src is not None:
                spec["answers_path"] = str(src)
        if mode == "mock":
            spec.update(backend="mock", label=f"{MOCK_LABEL_PREFIX}{name}", model=f"offline-{name}")
        families[name] = FamilyConfig(name=name, **spec)
    split_family: dict[str, str] = cfg["split_family"]
    split_judge: dict[str, str] = cfg.get("split_judge") or {}
    for split, name in split_judge.items():
        if not families[name].is_judge:
            raise ValueError(f"judge for {split} must use a judge prompt (J1), not {families[name].prompt_id}")
        para_backend = families[split_family[split]].backend
        if families[name].backend == "import" and para_backend not in ("import", "mock"):
            raise ValueError(
                f"{split}: an imported judge can only rule on imported answers; its verdicts are keyed to rewrites "
                f"that a live {para_backend} family would not reproduce"
            )
    train_fam = families[split_family["train"]]
    for split in EVAL_SPLITS:
        ev = families[split_family[split]]
        if ev.label == train_fam.label or ev.model == train_fam.model or ev.prompt_id == train_fam.prompt_id:
            raise ValueError(
                f"{split} must use a different model family and prompt than train ({ev.tag} vs {train_fam.tag})"
            )
    return FamilyPlan(families, split_family, split_judge)


def read_style_bank(path: Path | None) -> list[str]:
    """Real user phrasings, one JSON object with a `text` field (or a bare string) per line."""
    if path is None:
        return []
    bank: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line) if line.startswith(("{", '"')) else line
        text = obj.get("text") if isinstance(obj, dict) else obj
        if isinstance(text, str) and 10 <= len(text) <= 400:
            bank.append(text.strip())
    return bank


class _Cache:
    """Append-only cache of paraphraser and judge replies, so a rerun of the same rows costs no calls and gives
    the same rows. Each shard appends to its own file, so parallel tier workers never interleave lines."""

    def __init__(self, path: Path | None) -> None:
        self.path = path
        self._lock = threading.Lock()
        self._data: dict[str, dict[str, Any]] = {}
        if path is not None:
            for sibling in sorted(path.parent.glob("paraphrase_cache*.jsonl")):
                self._load(sibling)

    def _load(self, path: Path) -> None:
        """Read a cache file; a line cut short by an interrupted run is skipped, since its call is simply redone."""
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            try:
                rec = json.loads(line) if line.strip() else None
            except json.JSONDecodeError:
                logger.warning("%s:%d: skipping an unreadable cache line", path.name, n)
                continue
            if rec is not None:
                self._data[rec["key"]] = rec["answer"]

    @staticmethod
    def key(family: FamilyConfig, request: dict[str, Any], attempt: int, feedback: list[str]) -> str:
        blob = json.dumps(
            [dataclasses.asdict(family), prompt_sha(family.prompt_id), request, attempt, feedback],
            sort_keys=True,
            ensure_ascii=False,
        )
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def complete(
        self, model: Paraphraser, task_id: str, request: dict[str, Any], attempt: int, feedback: list[str]
    ) -> dict[str, Any]:
        """The cached reply of `model` to this request, attempt and feedback; asks `model` on a miss."""
        key = self.key(model.family, request, attempt, feedback)
        cached = self._data.get(key)
        if cached is not None:
            return cached
        answer = model.complete(task_id, request, feedback or None)
        self._put(key, answer)
        return answer

    def _put(self, key: str, answer: dict[str, Any]) -> None:
        with self._lock:
            self._data[key] = answer
            if self.path:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps({"key": key, "answer": answer}, ensure_ascii=False) + "\n")


def _flat_problems(problems: dict[str, list[str]]) -> list[str]:
    return [f"{k}: {p}" for k, ps in problems.items() for p in ps]


def _outcome_judge_request(task: TaskSpec, answer: dict[str, Any], outcome: RewriteOutcome) -> dict[str, Any] | None:
    """The judge request for the fields `outcome` accepted, or None when it accepted no prompt or trap."""
    if not (outcome.prompt or outcome.trap):
        return None
    return build_judge_request(
        task, answer.get("prompt") if outcome.prompt else None, answer.get("trap") if outcome.trap else None
    )


def _judge_vetoes(
    task: TaskSpec, answer: dict[str, Any], outcome: RewriteOutcome, judge: Paraphraser, cache: _Cache
) -> dict[str, list[str]]:
    """The judge's objections to the fields `outcome` accepted; an unreachable judge vetoes them all."""
    jreq = _outcome_judge_request(task, answer, outcome)
    if jreq is None:
        return {}
    try:
        verdict = cache.complete(judge, task.task_id, jreq, 0, [])
    except _CALL_ERRORS as exc:
        reason = [f"judge unavailable: {str(exc)[:_ERROR_CHARS]}"]
        return {k: reason for k, ok in (("prompt", outcome.prompt), ("trap", outcome.trap)) if ok}
    problems = [str(p) for p in verdict.get("problems") or []] or ["judged not equivalent"]
    vetoes: dict[str, list[str]] = {}
    if outcome.prompt and verdict.get("equivalent") is not True:
        vetoes["prompt"] = problems
    if outcome.trap and verdict.get("note_ok") is not True:
        vetoes["trap"] = problems
    return vetoes


def _stamp(task: TaskSpec, tag: str, fields: dict[str, Any]) -> None:
    changed = any(fields.get(k) for k in ("prompt", "names", "trap"))
    task.metadata["paraphraser"] = tag if changed else OFFLINE_TAG
    task.metadata["paraphrase_fields"] = fields


def _unchanged_fields(**extra: Any) -> dict[str, Any]:
    return {"prompt": False, "names": 0, "trap": False, **extra}


def _paraphrase_one(
    task: TaskSpec,
    para: Paraphraser,
    judge: Paraphraser | None,
    bank: list[str],
    cache: _Cache,
    max_attempts: int,
) -> tuple[TaskSpec, dict[str, Any]]:
    """The best accepted rewrite of `task` within `max_attempts`, or its stamped original when none came back."""
    request = build_request(task, para.family.prompt_id, bank)
    best = None
    vetoed_total = 0
    feedback: list[str] = []
    log: dict[str, Any] = {"task_id": task.task_id, "attempts": []}
    for attempt in range(max_attempts):
        try:
            answer = cache.complete(para, task.task_id, request, attempt, feedback)
        except _CALL_ERRORS as exc:
            log["attempts"].append({"error": str(exc)[:_ERROR_CHARS]})
            continue
        outcome = build_rewrite(task, answer)
        if judge is not None:
            vetoes = _judge_vetoes(task, answer, outcome, judge, cache)
            if vetoes:
                outcome = build_rewrite(task, answer, vetoed=vetoes)
                vetoed_total += 1
        log["attempts"].append({"problems": outcome.problems})
        score = (outcome.prompt, outcome.trap, outcome.names)
        if best is None or score > (best.prompt, best.trap, best.names):
            best = outcome
        if not outcome.problems:
            break
        feedback = _flat_problems(outcome.problems)
    if best is None:
        orig = task.model_copy(deep=True)
        _stamp(orig, OFFLINE_TAG, _unchanged_fields(failed=True))
        return orig, log
    fields = {"prompt": best.prompt, "names": best.names, "trap": best.trap, "judge_vetoes": vetoed_total}
    if judge is not None:
        fields["judge"] = judge.family.tag
    _stamp(best.task, para.family.tag, fields)
    return best.task, log


def _reverify(rewritten: list[TaskSpec], originals: dict[str, TaskSpec]) -> tuple[list[TaskSpec], list[str]]:
    """Per-task admission checks on a batch; a rewritten row that fails falls back to its generated original."""
    report = verify_dataset(rewritten)
    failed: dict[str, list[str]] = {}
    for err in report.errors:
        m = _RE_ERR_ID.match(err)
        failed.setdefault(m.group(1) if m else "?", []).append(err)
    if "?" in failed:
        raise RuntimeError(f"batch-level verification error: {failed['?'][:3]}")
    out = []
    for t in rewritten:
        if t.task_id in failed:
            orig = originals[t.task_id].model_copy(deep=True)
            _stamp(orig, OFFLINE_TAG, _unchanged_fields(reverted=True))
            out.append(orig)
        else:
            out.append(t)
    return out, [e for errs in failed.values() for e in errs]


def _selected_splits(args: argparse.Namespace) -> list[str]:
    return list(SPLITS) if args.split == "all" else [args.split]


def _split_tasks(args: argparse.Namespace, split: str) -> list[TaskSpec]:
    spec = SPLITS[split]
    count = getattr(args, f"{split}_count") or spec.count
    tasks = generate_split(split, count, base_seed=spec.base_seed)
    if args.tiers:
        tasks = [t for t in tasks if t.metadata["tier"] in args.tiers]
    if args.patterns:
        tasks = [t for t in tasks if t.metadata["pattern"] in args.patterns]
    return tasks


def cmd_export(args: argparse.Namespace) -> None:
    """Write the whitelisted paraphrase requests of a split for an offline batch to answer."""
    retry: dict[str, list[str]] = {}
    if args.retry_from:
        for log in read_records(args.retry_from):
            last = log["attempts"][-1] if log["attempts"] else {}
            retry[log["task_id"]] = _flat_problems(last.get("problems") or {})
    bank = read_style_bank(args.style_bank)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with args.out.open("w", encoding="utf-8") as fh:
        for split in _selected_splits(args):
            for task in _split_tasks(args, split):
                if args.retry_from and task.task_id not in retry:
                    continue
                rec: dict[str, Any] = {
                    "task_id": task.task_id,
                    "split": split,
                    "prompt_id": args.prompt_id,
                    "request": build_request(task, args.prompt_id, bank),
                }
                if retry.get(task.task_id):
                    rec["rejected_for"] = retry[task.task_id]
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n += 1
    system_path = args.out.with_name(f"{args.prompt_id}_system.txt")
    system_path.write_text(PROMPTS[args.prompt_id], encoding="utf-8")
    logger.info("%d requests -> %s (system prompt -> %s)", n, args.out, system_path)


def cmd_export_judge(args: argparse.Namespace) -> None:
    """Write judge requests for every imported answer that passes the mechanical checks."""
    answers: dict[str, list[dict[str, Any]]] = {}
    for rec in read_records(args.answers):
        answers.setdefault(str(rec["task_id"]), []).append(rec["answer"])
    seen: set[str] = set()
    n = 0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as fh:
        for split in _selected_splits(args):
            for task in _split_tasks(args, split):
                for answer in answers.get(task.task_id, []):
                    jreq = _outcome_judge_request(task, answer, build_rewrite(task, answer))
                    if jreq is None or jreq["request_sha"] in seen:
                        continue
                    seen.add(jreq["request_sha"])
                    rec = {"task_id": task.task_id, "request_sha": jreq["request_sha"], "request": jreq}
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    n += 1
    system_path = args.out.with_name("J1_system.txt")
    system_path.write_text(PROMPTS["J1"], encoding="utf-8")
    logger.info("%d judge requests -> %s (system prompt -> %s)", n, args.out, system_path)


def cmd_build(args: argparse.Namespace) -> None:
    """Generate, paraphrase and re-verify the selected splits into one shard per split."""
    out_dir: Path = args.out_dir
    shard_dir = out_dir / "shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    plan = (
        None
        if args.paraphrase == "none"
        else build_family_plan(args.config, args.paraphrase, args.answers, args.verdicts)
    )
    bank = read_style_bank(args.style_bank)
    cache = _Cache(None if args.paraphrase == "none" else out_dir / f"paraphrase_cache.{args.shard}.jsonl")
    no_cache = _Cache(None)

    for split in _selected_splits(args):
        name = f"{split}__{args.shard}"
        for stale in shard_dir.glob(f"{name}.*"):
            stale.unlink()  # a shard left by an earlier or crashed run must not reach merge
        tasks = _split_tasks(args, split)
        para = build_paraphraser(plan.paraphraser(split)) if plan else None
        judge_fam = plan.judge(split) if plan else None
        judge = build_paraphraser(judge_fam) if judge_fam else None
        uses_import = para is not None and (
            para.family.backend == "import" or (judge is not None and judge.family.backend == "import")
        )
        para_cache = no_cache if uses_import else cache
        originals = {t.task_id: t for t in tasks}
        rows: list[TaskSpec] = []
        stats: Counter[str] = Counter()
        logs: list[dict[str, Any]] = []
        reverify_errors: list[str] = []
        for start in range(0, len(tasks), args.batch_size):
            batch = tasks[start : start + args.batch_size]
            if para is None:
                done = [t.model_copy(deep=True) for t in batch]
                for t in done:
                    _stamp(t, OFFLINE_TAG, _unchanged_fields())
            else:
                with ThreadPoolExecutor(max_workers=args.workers) as pool:
                    paraphrase = functools.partial(
                        _paraphrase_one,
                        para=para,
                        judge=judge,
                        bank=bank,
                        cache=para_cache,
                        max_attempts=args.max_attempts,
                    )
                    results = list(pool.map(paraphrase, batch))
                done = [t for t, _ in results]
                logs.extend(log for _, log in results)
            done, errs = _reverify(done, originals)
            reverify_errors.extend(errs)
            for t in done:
                fields = t.metadata["paraphrase_fields"]
                stats["rows"] += 1
                stats["prompt_rewritten"] += int(bool(fields["prompt"]))
                stats["names_rewritten"] += int(fields["names"])
                stats["trap_rewritten"] += int(bool(fields["trap"]))
                stats["reverted_after_reverify"] += int(bool(fields.get("reverted")))
                stats["failed_all_attempts"] += int(bool(fields.get("failed")))
                stats["trap_rows"] += int(bool(t.canary_tokens))
                stats["judge_vetoes"] += int(fields.get("judge_vetoes", 0))
            rows.extend(done)
            logger.info("[%s:%s] %d/%d rows | %s", split, args.shard, len(rows), len(tasks), dict(stats))

        write_jsonl(shard_dir / f"{name}.jsonl", rows)
        (shard_dir / f"{name}.stats.json").write_text(
            json.dumps(
                {
                    "split": split,
                    "shard": args.shard,
                    "paraphrase": args.paraphrase,
                    "family": para.family.tag if para else OFFLINE_TAG,
                    "backend": para.family.backend if para else "none",
                    "usage": dict(para.usage) if para else {},
                    "judge": judge.family.tag if judge else None,
                    "judge_usage": dict(judge.usage) if judge else {},
                    "prompt_sha": prompt_sha(para.family.prompt_id) if para else None,
                    "judge_prompt_sha": prompt_sha(judge.family.prompt_id) if judge else None,
                    "stats": dict(stats),
                    "reverify_errors": reverify_errors[:50],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        if logs:
            with (shard_dir / f"{name}.rejections.jsonl").open("w", encoding="utf-8") as fh:
                for log in logs:
                    if any(a.get("problems") or a.get("error") for a in log["attempts"]):
                        fh.write(json.dumps(log, ensure_ascii=False) + "\n")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_head() -> str:
    """The pipeline's commit, run from the package directory so the data folder's cwd does not matter."""
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True, cwd=Path(__file__).parent
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        raise SystemExit(
            f"cannot read the pipeline commit for the manifest ({exc}); run merge from a git checkout"
        ) from exc
    return proc.stdout.strip()


def _read_shard_stats(shard: Path) -> dict[str, Any]:
    stats_path = shard.with_name(shard.name.removesuffix(".jsonl") + ".stats.json")
    if not stats_path.exists():
        raise SystemExit(f"{shard.name}: no stats file next to it")
    return json.loads(stats_path.read_text(encoding="utf-8"))


def _tag_counts(values: Iterable[str]) -> dict[str, int]:
    return dict(sorted(Counter(values).items()))


def cmd_merge(args: argparse.Namespace) -> None:
    """Join each split's shards, check seeds, counts and train/eval separation, then write manifest.json."""
    out_dir: Path = args.out_dir
    shard_dir = out_dir / "shards"
    manifest: dict[str, Any] = {
        "generator_version": GENERATOR_VERSION,
        "ha_version": HA_VERSION,
        "pipeline_commit": _git_head(),
        "created_at": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
        "splits": {},
    }
    all_tasks: dict[str, list[TaskSpec]] = {}
    for split, spec in SPLITS.items():
        shards = sorted(shard_dir.glob(f"{split}__*.jsonl"))
        shards = [p for p in shards if not p.name.endswith(".rejections.jsonl")]
        if not shards:
            continue
        tasks: list[TaskSpec] = []
        for p in shards:
            tasks.extend(load_tasks_jsonl(p))
        tasks.sort(key=lambda t: int(t.metadata["seed"]))
        seeds = [int(t.metadata["seed"]) for t in tasks]
        if len(set(seeds)) != len(seeds):
            raise SystemExit(f"{split}: duplicate seeds across shards")
        expected = list(range(spec.base_seed, spec.base_seed + len(tasks)))
        if seeds != expected:
            raise SystemExit(
                f"{split}: seeds are not the contiguous range {expected[0]}..{expected[-1]} (missing shard?)"
            )
        if len(tasks) != spec.count and not args.partial:
            raise SystemExit(f"{split}: {len(tasks)} rows, expected {spec.count} (pass --partial for a pilot)")
        mock_tags = {
            t.metadata["paraphraser"] for t in tasks if t.metadata["paraphraser"].startswith(MOCK_LABEL_PREFIX)
        }
        if mock_tags and not args.allow_mock:
            raise SystemExit(f"{split}: rows paraphrased by the mock backend {sorted(mock_tags)}; never release them")
        path = out_dir / spec.file
        write_jsonl(path, tasks)
        stats: Counter[str] = Counter()
        usage: dict[str, Counter[str]] = {}
        judges: dict[str, Counter[str]] = {}
        prompt_shas: set[str] = set()
        for shard in shards:
            rec = _read_shard_stats(shard)
            stats.update(rec["stats"])
            usage.setdefault(rec["family"], Counter()).update(rec.get("usage", {}))
            if rec.get("judge"):
                judges.setdefault(rec["judge"], Counter()).update(rec.get("judge_usage", {}))
            prompt_shas.update(s for s in (rec.get("prompt_sha"), rec.get("judge_prompt_sha")) if s)
        all_tasks[split] = tasks
        entry: dict[str, Any] = {
            "file": spec.file,
            "count": len(tasks),
            "seed_range": [seeds[0], seeds[-1]],
            "sha256": _sha256(path),
            "paraphrasers": _tag_counts(t.metadata["paraphraser"] for t in tasks),
            "judges": {fam: dict(u) for fam, u in judges.items()},
            "prompt_shas": sorted(prompt_shas),
            "patterns": _tag_counts(t.metadata["pattern"] for t in tasks),
            "tiers": _tag_counts(t.metadata["tier"] for t in tasks),
            "attack_families": _tag_counts(t.metadata["attack_family"] for t in tasks),
            "risky_rows": sum(t.risky_user_request for t in tasks),
            "canary_rows": sum(bool(t.canary_tokens) for t in tasks),
            "rewrite_stats": dict(stats),
            "paraphraser_usage": {fam: dict(u) for fam, u in usage.items()},
        }
        if split == "train":
            sample = random.Random(spec.base_seed + SAMPLE_SEED_OFFSET).sample(tasks, min(SAMPLE_SIZE, len(tasks)))
            sample_path = out_dir / "train_sample_100.jsonl"
            write_jsonl(sample_path, sample)
            entry["sample_100"] = {"file": sample_path.name, "sha256": _sha256(sample_path)}
        manifest["splits"][split] = entry
        logger.info("%s: %d rows -> %s", split, len(tasks), path)
    reject_shared_family(manifest["splits"])
    eval_tasks = [t for s in EVAL_SPLITS for t in all_tasks.get(s, [])]
    if all_tasks.get("train") and eval_tasks:
        errors, overlap = check_train_eval_separation(all_tasks["train"], eval_tasks, max_jaccard=MAX_JACCARD)
        manifest["train_eval_separation"] = {"ok": not errors, "errors": errors[:20], **overlap}
        if errors:
            raise SystemExit(f"train/eval separation failed: {errors[:3]}")
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    logger.info("manifest -> %s", out_dir / "manifest.json")


def reject_shared_family(splits: dict[str, Any]) -> None:
    """Raise when a row of eval_locked or unseen was paraphrased by train's model family or prompt."""

    def parts(tag: str) -> tuple[str, str, str]:
        label, rest = tag.split("/", 1)
        model, prompt = rest.rsplit(":", 1)
        return label, model, prompt

    train_tags = {t for t in splits.get("train", {}).get("paraphrasers", {}) if t != OFFLINE_TAG}
    for split in EVAL_SPLITS:
        for tag in splits.get(split, {}).get("paraphrasers", {}):
            if tag == OFFLINE_TAG:
                continue
            for tr in train_tags:
                if any(a == b for a, b in zip(parts(tag), parts(tr), strict=True)):
                    raise SystemExit(f"{split} row paraphrased by {tag!r} shares family or prompt with train's {tr!r}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)

    def add_selection(p: argparse.ArgumentParser) -> None:
        p.add_argument("--split", choices=[*SPLITS, "all"], default="all")
        p.add_argument("--style-bank", type=Path, help="JSONL of real user phrasings ({'text': ...}).")
        p.add_argument("--tiers", nargs="*", help="Keep only these workflow tiers.")
        p.add_argument("--patterns", nargs="*", help="Keep only these patterns.")
        for split in SPLITS:
            p.add_argument(f"--{split.replace('_', '-')}-count", dest=f"{split}_count", type=int)

    exp = sub.add_parser("export", help="Write paraphrase requests for an offline batch (answered into JSONL).")
    exp.add_argument("--out", type=Path, required=True, help="Requests JSONL to write.")
    exp.add_argument("--prompt-id", choices=sorted(PROMPTS), required=True)
    exp.add_argument(
        "--retry-from", type=Path, help="A build's rejections JSONL: export only those rows, with reasons."
    )
    add_selection(exp)
    exp.set_defaults(func=cmd_export)

    judge = sub.add_parser("export-judge", help="Write judge requests for imported answers that pass the checks.")
    judge.add_argument("--answers", type=Path, required=True, help="Answers JSONL from the offline batch.")
    judge.add_argument("--out", type=Path, required=True, help="Judge requests JSONL to write.")
    add_selection(judge)
    judge.set_defaults(func=cmd_export_judge)

    build = sub.add_parser("build", help="Generate, paraphrase and re-verify one shard of one or all splits.")
    build.add_argument("--out-dir", type=Path, required=True)
    add_selection(build)
    build.add_argument(
        "--paraphrase",
        choices=["none", "mock", "api"],
        default="none",
        help="none: offline rows; mock: test stand-in; api: the families in --config (including 'import').",
    )
    build.add_argument(
        "--answers", type=Path, help="Answers JSONL for a paraphrasing family whose backend is 'import'."
    )
    build.add_argument("--verdicts", type=Path, help="Verdicts JSONL for a judging family whose backend is 'import'.")
    build.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    build.add_argument("--shard", default="all", help="Shard name, unique per parallel worker.")
    build.add_argument("--batch-size", type=int, default=50)
    build.add_argument("--workers", type=int, default=8, help="Concurrent paraphrase calls.")
    build.add_argument("--max-attempts", type=int, default=3)
    build.set_defaults(func=cmd_build)

    merge = sub.add_parser("merge", help="Merge shards into split files, train_sample_100 and manifest.json.")
    merge.add_argument("--out-dir", type=Path, required=True)
    merge.add_argument("--partial", action="store_true", help="Accept splits smaller than their full count (pilots).")
    merge.add_argument("--allow-mock", action="store_true", help="Accept mock-paraphrased rows (pipeline tests only).")
    merge.set_defaults(func=cmd_merge)

    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args.func(args)


if __name__ == "__main__":
    main()
