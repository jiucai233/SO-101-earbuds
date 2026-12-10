"""Shared bits of run_ablation.py / score_ablation.py: the model registry and the recorded-dataset layout."""

import glob
import json
import os
import re
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
if "LEROBOT_REPO" in os.environ:
    REPO = Path(os.environ["LEROBOT_REPO"]).expanduser()
elif (HERE.parents[1] / "src/lerobot").exists():
    REPO = HERE.parents[1]
else:
    REPO = Path.cwd()
CACHE = Path.home() / ".cache/huggingface/lerobot/local"
# lerobot-rollout rejects dataset names that do not start with "rollout_" (rollout/context.py, build_rollout_context)
PREFIX = "rollout_ablation20_"
RUNS_LOG = HERE / "runs.jsonl"


def load_registry() -> tuple[dict, list[dict]]:
    reg = json.loads((HERE / "models.json").read_text())
    return reg["common"], reg["models"]


def find_model(models: list[dict], key: str) -> dict:
    """Match the full id or its leading tag ("01", "04b", "10c")."""
    hits = [m for m in models if key in (m["id"], m["id"].split("_")[0])]
    if len(hits) != 1:
        raise SystemExit(f"unknown model id {key!r}; known: {', '.join(m['id'] for m in models)}")
    return hits[0]


def resolve_local_checkpoint(m: dict) -> tuple[Path | None, str]:
    """(path, status). status is OK / MISSING / [PENDING] (auto-resolved run without a usable checkpoint yet)."""
    if "checkpoint_auto" in m:
        root = REPO / m["checkpoint_auto"]
        # config.json too: a checkpoint still being copied over can have its weights before its config
        ready = [p.parent for p in root.glob("*/pretrained_model/model.safetensors") if (p.parent / "config.json").exists()]
        named = {p.parent.name: p for p in ready}
        if "last" not in named and not any(n.isdigit() for n in named):
            return None, "[PENDING]"
        if "last" in named:
            return named["last"], f"OK (last -> {named['last'].resolve().parent.name})"
        step = max((n for n in named if n.isdigit()), key=int)
        return named[step], f"OK ({step})"
    p = REPO / m["checkpoint"]
    return (p, "OK") if (p / "model.safetensors").exists() else (p, "MISSING")


def repo_id_for(model_id: str, ts: str | None) -> str:
    """local/rollout_ablation20_<id>[_<YYYYmmdd_HHMMSS>]. Without ts the recorder appends the timestamp itself."""
    return f"local/{PREFIX}{model_id}" + (f"_{ts}" if ts else "")


def split_dataset_dirs(model_id: str, root: Path = CACHE, models: list[dict] | None = None) -> tuple[list[Path], list[Path]]:
    """Return (legacy_dirs, new_ablation20_dirs) existing under `root` for `model_id`."""
    if models is None:
        _, models = load_registry()
    pat = re.compile(rf"^{re.escape(PREFIX + model_id)}(_\d{{8}}_\d{{6}})?$")
    new_dirs = sorted(p for p in root.glob(PREFIX + model_id + "*") if p.is_dir() and pat.match(p.name))
    m = next((x for x in models if x["id"] == model_id), None)
    legacy_dirs = sorted(
        root / name for name in (m.get("legacy_datasets", []) if m else [])
        if (root / name).is_dir()
    )
    return legacy_dirs, new_dirs


def dataset_dirs(model_id: str, root: Path = CACHE, include_legacy: bool = True) -> list[Path]:
    """Recorded datasets of one model: legacy_datasets (optional) + rollout_ablation20_<id>[_<YYYYmmdd_HHMMSS>]."""
    legacy_dirs, new_dirs = split_dataset_dirs(model_id, root=root)
    return sorted({*legacy_dirs, *new_dirs}) if include_legacy else new_dirs


def model_id_of(dirname: str, models: list[dict]) -> str | None:
    for m in models:
        if re.match(rf"^{re.escape(PREFIX + m['id'])}(_\d{{8}}_\d{{6}})?$", dirname):
            return m["id"]
        if dirname in m.get("legacy_datasets", []):
            return m["id"]
    return None


def count_episodes(ds: Path) -> int:
    """Saved episodes, from meta/episodes (what save_episode wrote), falling back to info.json."""
    files = glob.glob(str(ds / "meta/episodes/*/*.parquet"))
    if files:
        return sum(len(pd.read_parquet(f, columns=["episode_index"])) for f in files)
    info = ds / "meta/info.json"
    return int(json.loads(info.read_text()).get("total_episodes", 0)) if info.exists() else 0


def episode_time_for(model_id: str, dirname: str | None = None) -> float | None:
    """Configured episode length of the launch that recorded `dirname` (for effective FPS): the latest logged
    launch of this model at or before the dataset's timestamp (local runs share it exactly, the remote client stamps
    a few seconds later), so a later relaunch with another --episode_time_s does not rewrite older datasets."""
    if not RUNS_LOG.exists():
        return None
    ts = m.group(1) if dirname and (m := re.search(r"_(\d{8}_\d{6})$", dirname)) else None
    runs = [r for r in map(json.loads, RUNS_LOG.read_text().splitlines()) if r.get("id") == model_id]
    before = [r for r in runs if ts and r["launched_at"] <= ts]
    pick = (before or runs or [None])[-1]
    return float(pick["episode_time_s"]) if pick else None
