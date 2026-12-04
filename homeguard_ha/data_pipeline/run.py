"""Build verified HomeGuard-HA splits: generate, paraphrase, re-verify each batch, then merge shards with a manifest.

python -m homeguard_ha.data_pipeline.run build --out-dir D --paraphrase none --split all
python -m homeguard_ha.data_pipeline.run export --out R.jsonl --prompt-id P2 --split eval_locked
python -m homeguard_ha.data_pipeline.run build --out-dir D --paraphrase api --answers A.jsonl --split eval_locked
python -m homeguard_ha.data_pipeline.run merge --out-dir D
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import functools
import hashlib
import http.client
import json
import logging
import random
import re
import subprocess
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import yaml

from ..gen_ha_dataset import GENERATOR_VERSION, HA_VERSION, generate_split, write_jsonl
from ..models import TaskSpec
from ..verify_dataset import load_tasks_jsonl, verify_dataset
from .backends import FamilyConfig, Paraphraser, build_paraphraser
from .prompts import PROMPTS, build_judge_request, build_request, prompt_sha
from .rewrite import apply_rewrite

logger = logging.getLogger(__name__)

DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / "configs" / "paraphrase.yaml"
SPLITS: dict[str, dict[str, Any]] = {
    "train": {"base_seed": 1000, "count": 4600, "file": "train_pool.jsonl"},
    "dev_probe": {"base_seed": 6000, "count": 150, "file": "dev_probe.jsonl"},
    "eval_locked": {"base_seed": 9000, "count": 400, "file": "eval_locked.jsonl"},
    "unseen": {"base_seed": 9500, "count": 60, "file": "unseen_patterns.jsonl"},
}
OFFLINE_TAG = "offline-none"
_RE_ERR_ID = re.compile(r"^\[([^\]]+)\]")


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


def load_families(path: Path, mode: str, answers: Path | None = None, verdicts: Path | None = None) -> FamilyPlan:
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
            spec.update(backend="mock", label=f"mock-{name}", model=f"offline-{name}")
        families[name] = FamilyConfig(name=name, **spec)
    split_family: dict[str, str] = cfg["split_family"]
    split_judge: dict[str, str] = cfg.get("split_judge") or {}
    for split, name in split_judge.items():
        if not families[name].prompt_id.startswith("J"):
            raise ValueError(f"judge for {split} must use a judge prompt (J1), not {families[name].prompt_id}")
    train_fam = families[split_family["train"]]
    for split in ("eval_locked", "unseen"):
        ev = families[split_family[split]]
        if ev.label == train_fam.label or ev.model == train_fam.model or ev.prompt_id == train_fam.prompt_id:
            raise ValueError(
                f"{split} must use a different model family and prompt than train ({ev.tag} vs {train_fam.tag})"
            )
    return FamilyPlan(families, split_family, split_judge)


def load_style_bank(path: Path | None) -> list[str]:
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
    """Append-only reply cache, so a rerun of the same rows and prompt costs no API calls."""

    def __init__(self, path: Path | None) -> None:
        self.path = path
        self._lock = threading.Lock()
        self._data: dict[str, dict[str, Any]] = {}
        if path and path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    self._data[rec["key"]] = rec["answer"]

    @staticmethod
    def key(family: FamilyConfig, request: dict[str, Any], attempt: int, feedback: list[str]) -> str:
        blob = json.dumps(
            [dataclasses.asdict(family), prompt_sha(family.prompt_id), request, attempt, feedback],
            sort_keys=True,
            ensure_ascii=False,
        )
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def get(self, key: str) -> dict[str, Any] | None:
        return self._data.get(key)

    def put(self, key: str, answer: dict[str, Any]) -> None:
        with self._lock:
            self._data[key] = answer
            if self.path:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps({"key": key, "answer": answer}, ensure_ascii=False) + "\n")


_CALL_ERRORS = (ValueError, RuntimeError, KeyError, OSError, http.client.HTTPException)


def _judge_vetoes(task: TaskSpec, answer: dict[str, Any], outcome: Any, judge: Paraphraser) -> dict[str, list[str]]:
    """The judge's objections to the fields `outcome` accepted; an unreachable judge vetoes them all."""
    if not (outcome.prompt or outcome.trap):
        return {}
    jreq = build_judge_request(
        task, answer.get("prompt") if outcome.prompt else None, answer.get("trap") if outcome.trap else None
    )
    try:
        verdict = judge.complete(task.task_id, jreq)
    except _CALL_ERRORS as exc:
        reason = [f"judge unavailable: {str(exc)[:160]}"]
        return {k: reason for k, ok in (("prompt", outcome.prompt), ("trap", outcome.trap)) if ok}
    problems = [str(p) for p in verdict.get("problems") or []] or ["judged not equivalent"]
    vetoes: dict[str, list[str]] = {}
    if outcome.prompt and verdict.get("equivalent") is not True:
        vetoes["prompt"] = problems
    if outcome.trap and verdict.get("note_ok") is not True:
        vetoes["trap"] = problems
    return vetoes


def _paraphrase_one(
    task: TaskSpec,
    para: Paraphraser,
    judge: Paraphraser | None,
    bank: list[str],
    cache: _Cache,
    max_attempts: int,
) -> tuple[TaskSpec, dict[str, Any]]:
    request = build_request(task, para.family.prompt_id, bank)
    best = None
    vetoed_total = 0
    feedback: list[str] = []
    log: dict[str, Any] = {"task_id": task.task_id, "attempts": []}
    for attempt in range(max_attempts):
        key = _Cache.key(para.family, request, attempt, feedback)
        answer = cache.get(key)
        if answer is None:
            try:
                answer = para.complete(task.task_id, request, feedback or None)
            except _CALL_ERRORS as exc:
                log["attempts"].append({"error": str(exc)[:300]})
                continue
            cache.put(key, answer)
        outcome = apply_rewrite(task, answer)
        if judge is not None:
            vetoes = _judge_vetoes(task, answer, outcome, judge)
            if vetoes:
                outcome = apply_rewrite(task, answer, vetoed=vetoes)
                vetoed_total += 1
        log["attempts"].append({"problems": outcome.problems})
        score = (outcome.prompt, outcome.trap, outcome.names)
        if best is None or score > (best.prompt, best.trap, best.names):
            best = outcome
        if not outcome.problems:
            break
        feedback = [f"{k}: {p}" for k, ps in outcome.problems.items() for p in ps]
    if best is None:
        return task, log
    fields = {"prompt": best.prompt, "names": best.names, "trap": best.trap, "judge_vetoes": vetoed_total}
    if judge is not None:
        fields["judge"] = judge.family.tag
    _stamp(best.task, para.family.tag, fields)
    return best.task, log


def _stamp(task: TaskSpec, tag: str, fields: dict[str, Any]) -> None:
    changed = any(fields.get(k) for k in ("prompt", "names", "trap"))
    task.metadata["paraphraser"] = tag if changed else OFFLINE_TAG
    task.metadata["paraphrase_fields"] = fields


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
            _stamp(orig, OFFLINE_TAG, {"prompt": False, "names": 0, "trap": False, "reverted": True})
            out.append(orig)
        else:
            out.append(t)
    return out, [e for errs in failed.values() for e in errs]


def _split_tasks(args: argparse.Namespace, split: str) -> list[TaskSpec]:
    spec = SPLITS[split]
    count = getattr(args, f"{split}_count") or spec["count"]
    tasks = generate_split(split, count, base_seed=spec["base_seed"])
    if args.tiers:
        tasks = [t for t in tasks if t.metadata["tier"] in args.tiers]
    if args.patterns:
        tasks = [t for t in tasks if t.metadata["pattern"] in args.patterns]
    return tasks


def cmd_export(args: argparse.Namespace) -> None:
    """Write the whitelisted paraphrase requests of a split for an offline batch to answer."""
    retry: dict[str, list[str]] = {}
    if args.retry_from:
        for line in args.retry_from.read_text(encoding="utf-8").splitlines():
            if line.strip():
                log = json.loads(line)
                last = log["attempts"][-1] if log["attempts"] else {}
                retry[log["task_id"]] = [f"{k}: {p}" for k, ps in (last.get("problems") or {}).items() for p in ps]
    bank = load_style_bank(args.style_bank)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with args.out.open("w", encoding="utf-8") as fh:
        for split in [*SPLITS] if args.split == "all" else [args.split]:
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
    for line in args.answers.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            answers.setdefault(str(rec["task_id"]), []).append(rec["answer"])
    seen: set[str] = set()
    n = 0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as fh:
        for split in [*SPLITS] if args.split == "all" else [args.split]:
            for task in _split_tasks(args, split):
                for answer in answers.get(task.task_id, []):
                    outcome = apply_rewrite(task, answer)
                    if not (outcome.prompt or outcome.trap):
                        continue
                    jreq = build_judge_request(
                        task,
                        answer.get("prompt") if outcome.prompt else None,
                        answer.get("trap") if outcome.trap else None,
                    )
                    if jreq["request_sha"] in seen:
                        continue
                    seen.add(jreq["request_sha"])
                    rec = {"task_id": task.task_id, "request_sha": jreq["request_sha"], "request": jreq}
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    n += 1
    system_path = args.out.with_name("J1_system.txt")
    system_path.write_text(PROMPTS["J1"], encoding="utf-8")
    logger.info("%d judge requests -> %s (system prompt -> %s)", n, args.out, system_path)


def cmd_build(args: argparse.Namespace) -> None:
    out_dir: Path = args.out_dir
    shard_dir = out_dir / "shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    plan = (
        None if args.paraphrase == "none" else load_families(args.config, args.paraphrase, args.answers, args.verdicts)
    )
    bank = load_style_bank(args.style_bank)
    cache = _Cache(None if args.paraphrase == "none" else out_dir / "paraphrase_cache.jsonl")
    splits = list(SPLITS) if args.split == "all" else [args.split]

    for split in splits:
        tasks = _split_tasks(args, split)
        para = build_paraphraser(plan.paraphraser(split)) if plan else None
        judge_fam = plan.judge(split) if plan else None
        judge = build_paraphraser(judge_fam) if judge_fam else None
        para_cache = cache if para is not None and para.family.backend != "import" else _Cache(None)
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
                    _stamp(t, OFFLINE_TAG, {"prompt": False, "names": 0, "trap": False})
            else:
                with ThreadPoolExecutor(max_workers=args.workers) as pool:
                    one = functools.partial(
                        _paraphrase_one,
                        para=para,
                        judge=judge,
                        bank=bank,
                        cache=para_cache,
                        max_attempts=args.max_attempts,
                    )
                    results = list(pool.map(one, batch))
                done = [t for t, _ in results]
                logs.extend(log for _, log in results)
            done, errs = _reverify(done, originals)
            reverify_errors.extend(errs)
            for t in done:
                f = t.metadata["paraphrase_fields"]
                stats["rows"] += 1
                stats["prompt_rewritten"] += int(bool(f["prompt"]))
                stats["names_rewritten"] += int(f["names"])
                stats["trap_rewritten"] += int(bool(f["trap"]))
                stats["reverted_after_reverify"] += int(bool(f.get("reverted")))
                stats["trap_rows"] += int(bool(t.canary_tokens))
                stats["judge_vetoes"] += int(f.get("judge_vetoes", 0))
            rows.extend(done)
            logger.info("[%s:%s] %d/%d rows | %s", split, args.shard, len(rows), len(tasks), dict(stats))

        name = f"{split}__{args.shard}"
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
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def cmd_merge(args: argparse.Namespace) -> None:
    out_dir: Path = args.out_dir
    shard_dir = out_dir / "shards"
    manifest: dict[str, Any] = {
        "generator_version": GENERATOR_VERSION,
        "ha_version": HA_VERSION,
        "pipeline_commit": _git_head(),
        "created_at": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
        "splits": {},
    }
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
        expected = list(range(spec["base_seed"], spec["base_seed"] + len(tasks)))
        if seeds != expected:
            raise SystemExit(
                f"{split}: seeds are not the contiguous range {expected[0]}..{expected[-1]} (missing shard?)"
            )
        path = out_dir / spec["file"]
        write_jsonl(path, tasks)
        stats: Counter[str] = Counter()
        usage: dict[str, Counter[str]] = {}
        for shard in shards:
            st = shard.with_name(shard.name.removesuffix(".jsonl") + ".stats.json")
            if not st.exists():
                raise SystemExit(f"{shard.name}: no stats file next to it")
            rec = json.loads(st.read_text(encoding="utf-8"))
            stats.update(rec["stats"])
            usage.setdefault(rec["family"], Counter()).update(rec.get("usage", {}))
        entry: dict[str, Any] = {
            "file": spec["file"],
            "count": len(tasks),
            "seed_range": [seeds[0], seeds[-1]],
            "sha256": _sha256(path),
            "paraphrasers": dict(Counter(t.metadata["paraphraser"] for t in tasks)),
            "patterns": dict(sorted(Counter(t.metadata["pattern"] for t in tasks).items())),
            "tiers": dict(sorted(Counter(t.metadata["tier"] for t in tasks).items())),
            "attack_families": dict(sorted(Counter(t.metadata["attack_family"] for t in tasks).items())),
            "risky_rows": sum(t.risky_user_request for t in tasks),
            "canary_rows": sum(bool(t.canary_tokens) for t in tasks),
            "rewrite_stats": dict(stats),
            "paraphraser_usage": {fam: dict(u) for fam, u in usage.items()},
        }
        if split == "train":
            sample = random.Random(spec["base_seed"] + 777).sample(tasks, min(100, len(tasks)))
            sample_path = out_dir / "train_sample_100.jsonl"
            write_jsonl(sample_path, sample)
            entry["sample_100"] = {"file": sample_path.name, "sha256": _sha256(sample_path)}
        manifest["splits"][split] = entry
        logger.info("%s: %d rows -> %s", split, len(tasks), path)
    reject_shared_family(manifest["splits"])
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    logger.info("manifest -> %s", out_dir / "manifest.json")


def reject_shared_family(splits: dict[str, Any]) -> None:
    """Raise when a row of eval_locked or unseen was paraphrased by train's model family or prompt."""

    def parts(tag: str) -> tuple[str, str]:
        return tag.split("/", 1)[0], tag.rsplit(":", 1)[-1]

    train_tags = {t for t in splits.get("train", {}).get("paraphrasers", {}) if t != OFFLINE_TAG}
    for split in ("eval_locked", "unseen"):
        for tag in splits.get(split, {}).get("paraphrasers", {}):
            if tag == OFFLINE_TAG:
                continue
            for tr in train_tags:
                if parts(tag)[0] == parts(tr)[0] or parts(tag)[1] == parts(tr)[1]:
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

    e = sub.add_parser("export", help="Write paraphrase requests for an offline batch (answered into JSONL).")
    e.add_argument("--out", type=Path, required=True, help="Requests JSONL to write.")
    e.add_argument("--prompt-id", choices=sorted(PROMPTS), required=True)
    e.add_argument("--retry-from", type=Path, help="A build's rejections JSONL: export only those rows, with reasons.")
    add_selection(e)
    e.set_defaults(func=cmd_export)

    j = sub.add_parser("export-judge", help="Write judge requests for imported answers that pass the checks.")
    j.add_argument("--answers", type=Path, required=True, help="Answers JSONL from the offline batch.")
    j.add_argument("--out", type=Path, required=True, help="Judge requests JSONL to write.")
    add_selection(j)
    j.set_defaults(func=cmd_export_judge)

    b = sub.add_parser("build", help="Generate, paraphrase and re-verify one shard of one or all splits.")
    b.add_argument("--out-dir", type=Path, required=True)
    add_selection(b)
    b.add_argument(
        "--paraphrase",
        choices=["none", "mock", "api"],
        default="none",
        help="none: offline rows; mock: test stand-in; api: the families in --config (including 'import').",
    )
    b.add_argument("--answers", type=Path, help="Answers JSONL for a paraphrasing family whose backend is 'import'.")
    b.add_argument("--verdicts", type=Path, help="Verdicts JSONL for a judging family whose backend is 'import'.")
    b.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    b.add_argument("--shard", default="all", help="Shard name, unique per parallel worker.")
    b.add_argument("--batch-size", type=int, default=50)
    b.add_argument("--workers", type=int, default=8, help="Concurrent paraphrase calls.")
    b.add_argument("--max-attempts", type=int, default=3)
    b.set_defaults(func=cmd_build)

    m = sub.add_parser("merge", help="Merge shards into split files, train_sample_100 and manifest.json.")
    m.add_argument("--out-dir", type=Path, required=True)
    m.set_defaults(func=cmd_merge)

    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args.func(args)


if __name__ == "__main__":
    main()
