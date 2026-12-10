"""Score the 20-episode ablation rollouts: automatic hold metric + manual placement labels -> review.html, summary.md.

    uv run python local/ablation_eval/score_ablation.py                      # all rollout_ablation20_* datasets
    uv run python local/ablation_eval/score_ablation.py --label-cli          # label unlabeled episodes 1/0
    uv run python local/ablation_eval/score_ablation.py --mark rollout_ablation20_03_act_v3_clean_c50_20261209_101500 4 1
    uv run python local/ablation_eval/score_ablation.py --include-20261208 --out local/ablation_eval/smoke \
        --labels local/ablation_eval/smoke/labels.json                       # smoke test on older rollouts

HOLD (same as local/export_rollout_clips.py): gripper commanded closed (action[:, 5] < 8) while still open >= 8, i.e.
something is in it. An episode "holds" when the longest contiguous HOLD run is >= 2.0 s. It is a grasp proxy only;
placement success is the manual label (1 / 0 / unlabeled) in labels.json, keyed by dataset dir name and episode.
Effective FPS = recorded frames / configured episode_time_s (from runs.jsonl; the dataset timestamps are synthetic
frame_index / fps, so they cannot show control-loop stalls). Datasets are only read, never modified.
"""

import argparse
import glob
import html
import json
import math
from pathlib import Path

import av
import cv2
import numpy as np
import pandas as pd

from registry import CACHE, HERE, PREFIX, REPO, episode_time_for, load_registry, model_id_of, resolve_local_checkpoint

HOLD_S = 2.0
SHORT_FRAC = 0.9
CAMS = ["front", "wrist"]


def hold_runs(state: np.ndarray, action: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(hold mask, running length of the current hold run). max(run) == longest_hold() in export_rollout_clips.py."""
    hold = (action[:, 5] < 8) & (state[:, 5] >= 8)
    run = np.zeros(len(hold), dtype=int)
    cur = 0
    for i, h in enumerate(hold):
        cur = cur + 1 if h else 0
        run[i] = cur
    return hold, run


def grab(root: Path, ep_meta: pd.Series, cam: str, idx: list[int], fps: int) -> dict[int, np.ndarray]:
    """Decode the requested in-episode frame indices of one camera (seek per frame)."""
    k = f"videos/observation.images.{cam}/"
    path = root / f"videos/observation.images.{cam}/chunk-{int(ep_meta[k + 'chunk_index']):03d}/file-{int(ep_meta[k + 'file_index']):03d}.mp4"
    t0 = float(ep_meta[k + "from_timestamp"])
    out: dict[int, np.ndarray] = {}
    with av.open(str(path)) as c:
        s = c.streams.video[0]
        for i in sorted(set(idx)):
            t = t0 + i / fps
            c.seek(int(t / s.time_base), stream=s, backward=True)
            last = None
            for f in c.decode(s):
                last = f
                if f.time >= t - 0.5 / fps:
                    break
            if last is not None:
                out[i] = last.to_ndarray(format="rgb24")
    return out


def thumb(root: Path, ep_meta: pd.Series, idx: int, fps: int, caption: str, dst: Path) -> None:
    tiles = []
    for cam in CAMS:
        img = grab(root, ep_meta, cam, [idx], fps).get(idx)
        tiles.append(np.zeros((480, 640, 3), np.uint8) if img is None else img)
    h = min(t.shape[0] for t in tiles)
    v = np.concatenate([cv2.resize(t, (int(t.shape[1] * h / t.shape[0]), h)) for t in tiles], 1)
    v = cv2.resize(v, (640, int(v.shape[0] * 640 / v.shape[1])))
    cv2.rectangle(v, (0, 0), (v.shape[1], 22), (0, 0, 0), -1)
    cv2.putText(v, caption, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.imwrite(str(dst), cv2.cvtColor(v, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 80])


def score_dataset(root: Path, thumbs: Path, ep_time: float | None, redo: bool, source: str = "new") -> list[dict]:
    fps = json.loads((root / "meta/info.json").read_text())["fps"]
    d = pd.concat(pd.read_parquet(f) for f in glob.glob(str(root / "data/*/*.parquet"))).sort_values("index")
    metas = pd.concat(pd.read_parquet(f) for f in glob.glob(str(root / "meta/episodes/*/*.parquet")))
    metas = metas.set_index("episode_index")
    rows = []
    for ep in sorted(ep for ep in d.episode_index.unique() if ep in metas.index):
        g = d[d.episode_index == ep]
        s, a = np.stack(g["observation.state"]), np.stack(g["action"])
        hold, run = hold_runs(s, a)
        n = len(g)
        best = int(run.max()) if n else 0
        key_idx = int(run.argmax()) if best else int(s[:, 5].argmin())
        key_kind = "hold" if best else "min_grip"
        shots = {}
        for tag, idx, cap in [("key", key_idx, f"ep{ep} {key_kind} t={key_idx / fps:.1f}s"),
                              ("final", n - 1, f"ep{ep} final t={(n - 1) / fps:.1f}s")]:
            dst = thumbs / f"{root.name}_ep{ep:03d}_{tag}.jpg"
            if redo or not dst.exists():
                thumb(root, metas.loc[ep], idx, fps, cap, dst)
            shots[tag] = dst
        rows.append({
            "dataset": root.name, "source": source, "episode": int(ep), "frames": n, "fps": fps,
            "max_hold_s": round(best / fps, 2), "hold_ok": best / fps >= HOLD_S,
            "hold_frac": round(float(hold.mean()), 3) if n else 0.0,
            "eff_fps": round(n / ep_time, 1) if ep_time else None,
            "key_kind": key_kind, "thumb_key": shots["key"], "thumb_final": shots["final"],
        })
    return rows


def load_labels(path: Path) -> dict[str, dict[str, int]]:
    return json.loads(path.read_text()) if path.exists() else {}


def save_labels(path: Path, labels: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(labels, indent=1, sort_keys=True) + "\n")


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (max(0.0, c - h), min(1.0, c + h))


def rate(k: int, n: int) -> str:
    if n == 0:
        return "—"
    lo, hi = wilson(k, n)
    return f"{k}/{n} ({100 * k / n:.0f}%, CI {100 * lo:.0f}–{100 * hi:.0f}%)"


def collect_dirs(args, models: list[dict]) -> list[Path]:
    dirs = [p for p in CACHE.glob(PREFIX + "*") if p.is_dir()]
    if not args.no_legacy:
        for m in models:
            for name in m.get("legacy_datasets", []):
                p = CACHE / name
                if p.is_dir():
                    dirs.append(p)
    if args.include_20261208:
        dirs += [p for p in CACHE.glob("*20261208*") if p.is_dir()]
    for x in args.extra_dirs:
        p = Path(x).expanduser()
        dirs += [q for q in (p.parent.glob(p.name) if any(ch in p.name for ch in "*?[") else [p]) if q.is_dir()]
    seen, out = set(), []
    for p in sorted(dirs):
        if p.resolve() not in seen and (p / "meta/info.json").exists():
            seen.add(p.resolve())
            out.append(p)
    return out


def group_rows(rows: list[dict], models: list[dict], labels: dict) -> list[dict]:
    """One group per registry model id (all its timestamped datasets), or per dataset for non-ablation dirs."""
    by_id = {m["id"]: m for m in models}
    groups: dict[str, dict] = {}
    for r in rows:
        mid = model_id_of(r["dataset"], models)
        key = mid or r["dataset"]
        g = groups.setdefault(key, {"key": key, "model": by_id.get(mid), "rows": []})
        r["label"] = labels.get(r["dataset"], {}).get(str(r["episode"]))
        g["rows"].append(r)
    for g in groups.values():
        # Ended early (→ / Esc / Ctrl+C all save the partial episode): much shorter than the group's typical episode.
        # Relative to the median because a slow control loop shortens every episode alike (frames are wall-clock).
        med = float(np.median([r["frames"] for r in g["rows"]]))
        for r in g["rows"]:
            r["short"] = r["frames"] < SHORT_FRAC * med
    order = {m["id"]: i for i, m in enumerate(models)}
    return sorted(groups.values(), key=lambda g: (order.get(g["key"], len(order)), g["key"]))


def stats(g: dict) -> dict:
    rs = g["rows"]
    leg = [r for r in rs if r.get("source") == "legacy"]
    new = [r for r in rs if r.get("source") != "legacy"]
    lab = [r for r in rs if r["label"] in (0, 1)]
    eff = [r["eff_fps"] for r in rs if r["eff_fps"] is not None]
    return {
        "n": len(rs), "leg_k": sum(r["hold_ok"] for r in leg), "leg_n": len(leg),
        "new_k": sum(r["hold_ok"] for r in new), "new_n": len(new),
        "hold_k": sum(r["hold_ok"] for r in rs),
        "place_k": sum(r["label"] == 1 for r in lab), "place_n": len(lab), "unlabeled": len(rs) - len(lab),
        "median_hold": float(np.median([r["max_hold_s"] for r in rs])) if rs else 0.0,
        # median: an episode ended early has fewer frames over the same configured episode_time_s
        "eff_fps": f"{np.median(eff):.1f}" if eff else "n/a",
        "short": sum(r["short"] for r in rs),
        "datasets": sorted({r["dataset"] for r in rs}),
    }


def checkpoint_of(m: dict | None) -> str:
    if m is None:
        return "—"
    if m["mode"] == "remote":
        return f"lab:{m['checkpoint']}"
    p, status = resolve_local_checkpoint(m)
    return f"{p.relative_to(REPO)}" if p is not None else status


def write_summary(path: Path, groups: list[dict], common: dict, models: list[dict]) -> None:
    target = common["num_episodes"]
    lines = [
        "# SO-101 earbuds · 20-episode real-robot ablation",
        "",
        f"Task: \"{common['task']}\" · target {target} episodes/model · "
        f"hold = longest run of (action[5] < 8 & state[5] >= 8) ≥ {HOLD_S:.1f}s (grasp proxy) · "
        "placement = manual label · CI = Wilson 95%.",
        "",
        "| ID | Model | Episodes (Leg+New) | Hold ≥ 2 s (auto total) | Legacy / New hold | Placement (manual) | Unlabeled | Med hold (s) | Eff. FPS |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    present = {g["key"] for g in groups}
    for g in groups:
        st = stats(g)
        m = g["model"]
        leg_s = f"{st['leg_k']}/{st['leg_n']}" if st["leg_n"] else "0/0"
        new_s = f"{st['new_k']}/{st['new_n']}" if st["new_n"] else "0/0"
        lines.append(
            f"| {g['key'].split('_')[0] if m else '—'} | {m['label'] if m else g['key']} | {st['n']} / {target if m else '—'} ({st['leg_n']}+{st['new_n']}) "
            f"| {rate(st['hold_k'], st['n'])} | {leg_s} / {new_s} | {rate(st['place_k'], st['place_n'])} | {st['unlabeled']} "
            f"| {st['median_hold']:.1f} | {st['eff_fps']} |"
        )
    missing = [m for m in models if m["id"] not in present]
    if missing:
        lines += ["", "Not recorded yet: " + ", ".join(f"`{m['id']}`" for m in missing)]
    lines += ["", f"Ended early = fewer than {SHORT_FRAC:.0%} of the model's median frames: → (stop on success), Esc or "
              "Ctrl+C all save the partial episode, and it is counted and scored like any other."]
    lines += ["", "## Run conditions", "",
              f"- robot: {' '.join(common['robot_args'][:3])}; episode {common['episode_time_s']} s, reset {common['reset_time_s']} s",
              "- local models: lerobot-rollout episodic on MPS, native n_action_steps (no override); "
              "remote pi05: policy_server_rtc on lab 4090 via robot_client_record.py",
              "- no domain randomization or camera cropping at inference; training-time augmentation is as named in the model label",
              "- single rollout seed per model (real robot); the policy seeds of the training runs are not re-logged here", "",
              "## Checkpoints & datasets", ""]
    for g in groups:
        st = stats(g)
        m = g["model"]
        extra = f" · serving `{' '.join(m['server_args'])}`" if m and m["mode"] == "remote" else ""
        lines.append(f"- **{g['key']}** — `{checkpoint_of(m)}`{extra} · data: " + ", ".join(f"`{d}`" for d in st["datasets"]))
    path.write_text("\n".join(lines) + "\n")


CSS = """body{font-family:-apple-system,Helvetica,sans-serif;margin:24px;color:#111}
h1{font-size:20px}h2{font-size:16px;margin-top:32px;border-bottom:1px solid #ccc;padding-bottom:4px}
table{border-collapse:collapse;font-size:13px}td,th{border:1px solid #ddd;padding:4px 8px;vertical-align:middle}
th{background:#f4f4f4}img{width:320px;display:block}.ok{color:#0a7d32;font-weight:600}.no{color:#b00020}
.un{color:#888}code{font-size:11px;background:#f4f4f4;padding:1px 3px}.sum td{text-align:right}.sum td:nth-child(2){text-align:left}"""


def write_html(path: Path, groups: list[dict], labels_path: Path, summary_md: Path) -> None:
    rel = lambda p: Path(p).relative_to(path.parent).as_posix()  # noqa: E731
    e = html.escape
    out = [f"<!doctype html><meta charset=utf-8><title>Ablation review</title><style>{CSS}</style>",
           "<h1>SO-101 earbuds · 20-episode ablation review</h1>",
           f"<p>HOLD ≥ {HOLD_S:.1f}s is automatic (grasp proxy). Placement success is manual: "
           f"<code>score_ablation.py --mark &lt;dataset&gt; &lt;ep&gt; 1|0</code> → <code>{e(str(labels_path))}</code>. "
           f"PPT table: <code>{e(summary_md.name)}</code>.</p>",
           "<table class=sum><tr><th>ID</th><th>Model</th><th>Episodes</th><th>Ended early</th><th>Placement</th><th>Unlabeled</th>"
           "<th>Hold ≥ 2 s</th><th>Median hold (s)</th><th>Eff. FPS</th></tr>"]
    for g in groups:
        st, m = stats(g), g["model"]
        out.append(f"<tr><td>{e(g['key'].split('_')[0] if m else '—')}</td><td><a href='#{e(g['key'])}'>"
                   f"{e(m['label'] if m else g['key'])}</a></td><td>{st['n']}</td><td>{st['short']}</td><td>{e(rate(st['place_k'], st['place_n']))}</td>"
                   f"<td>{st['unlabeled']}</td><td>{e(rate(st['hold_k'], st['n']))}</td><td>{st['median_hold']:.1f}</td>"
                   f"<td>{st['eff_fps']}</td></tr>")
    out.append("</table>")
    for g in groups:
        m = g["model"]
        out.append(f"<h2 id='{e(g['key'])}'>{e(g['key'])}{' · ' + e(m['label']) if m else ''}</h2>")
        out.append("<table><tr><th>Dataset / ep</th><th>Frames</th><th>Max hold</th><th>Placement</th>"
                   "<th>Key frame</th><th>Final frame</th></tr>")
        for r in g["rows"]:
            hold = f"<span class={'ok' if r['hold_ok'] else 'no'}>{r['max_hold_s']:.1f}s</span>"
            lab = {1: "<span class=ok>1 success</span>", 0: "<span class=no>0 fail</span>"}.get(
                r["label"], "<span class=un>unlabeled</span>")
            fps = f"<br>{r['eff_fps']} eff fps" if r["eff_fps"] is not None else ""
            fps += "<br><span class=no>ended early</span>" if r["short"] else ""
            out.append(
                f"<tr><td>{e(r['dataset'])}<br><b>ep {r['episode']}</b></td><td>{r['frames']}{fps}</td><td>{hold}</td>"
                f"<td>{lab}<br><code>--mark {e(r['dataset'])} {r['episode']} 1</code></td>"
                f"<td><img src='{e(rel(r['thumb_key']))}' loading=lazy></td>"
                f"<td><img src='{e(rel(r['thumb_final']))}' loading=lazy></td></tr>")
        out.append("</table>")
    path.write_text("\n".join(out) + "\n")


def label_cli(rows: list[dict], labels: dict, labels_path: Path) -> None:
    todo = [r for r in rows if str(r["episode"]) not in labels.get(r["dataset"], {})]
    print(f"{len(todo)} unlabeled episodes. Enter 1 (placed) / 0 (not) / s (skip) / q (quit).")
    for r in todo:
        print(f"\n{r['dataset']} ep{r['episode']}: {r['frames']} frames, max hold {r['max_hold_s']:.1f}s")
        print(f"  {r['thumb_key']}\n  {r['thumb_final']}")
        while (ans := input("  placed? [1/0/s/q] ").strip().lower()) not in ("1", "0", "s", "q"):
            pass
        if ans == "q":
            break
        if ans in ("0", "1"):
            labels.setdefault(r["dataset"], {})[str(r["episode"])] = int(ans)
            save_labels(labels_path, labels)


def main() -> None:
    common, models = load_registry()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--extra-dirs", nargs="*", default=[], help="more dataset dirs (globs allowed)")
    p.add_argument("--no-legacy", action="store_true", help="score only new rollout_ablation20_* datasets")
    p.add_argument("--include-20261208", action="store_true", help="also score ~/.cache/.../local/*20261208* (smoke)")
    p.add_argument("--out", default=str(HERE), help="where thumbs/, review.html, summary.md, scores.csv go")
    p.add_argument("--labels", default=str(HERE / "labels.json"))
    p.add_argument("--mark", nargs=3, metavar=("DATASET", "EP", "LABEL"), help="set a placement label and exit")
    p.add_argument("--label-cli", action="store_true", help="interactively label unlabeled episodes")
    p.add_argument("--episode-time-s", type=float, help="episode length for eff. FPS of datasets not in runs.jsonl")
    p.add_argument("--redo-thumbs", action="store_true")
    args = p.parse_args()
    out, labels_path = Path(args.out).expanduser().resolve(), Path(args.labels).expanduser().resolve()
    labels = load_labels(labels_path)

    if args.mark:
        ds, ep, val = Path(args.mark[0]).name, int(args.mark[1]), args.mark[2]
        if val not in ("0", "1"):
            raise SystemExit("LABEL must be 0 or 1")
        if not (CACHE / ds).exists():
            print(f"warning: {CACHE / ds} does not exist (label stored anyway)")
        labels.setdefault(ds, {})[str(ep)] = int(val)
        save_labels(labels_path, labels)
        print(f"{ds} ep{ep} = {val} -> {labels_path}")
        return

    legacy_names = {name for m in models for name in m.get("legacy_datasets", [])}
    dirs = collect_dirs(args, models)
    if not dirs:
        print(f"no datasets found ({CACHE}/{PREFIX}*); nothing to score")
    thumbs = out / "thumbs"
    thumbs.mkdir(parents=True, exist_ok=True)
    rows = []
    for ds in dirs:
        mid = model_id_of(ds.name, models)
        src = "legacy" if ds.name in legacy_names else "new"
        ep_time = (episode_time_for(mid, ds.name) if mid else None) or args.episode_time_s
        if not glob.glob(str(ds / "data/*/*.parquet")):
            print(f"skip {ds.name}: no saved episodes")
            continue
        try:
            rs = score_dataset(ds, thumbs, ep_time, args.redo_thumbs, source=src)
        except (ValueError, KeyError, FileNotFoundError, av.error.FFmpegError) as err:
            print(f"skip {ds.name}: {type(err).__name__}: {err}")
            continue
        print(f"{ds.name} [{src}]: {len(rs)} eps, hold>=2s {sum(r['hold_ok'] for r in rs)}/{len(rs)}, "
              f"max holds {[r['max_hold_s'] for r in rs]}")
        rows += rs

    if args.label_cli:
        label_cli(rows, labels, labels_path)
    groups = group_rows(rows, models, labels)
    if rows:
        pd.DataFrame([{k: (str(v) if isinstance(v, Path) else v) for k, v in r.items()} for r in rows]).to_csv(
            out / "scores.csv", index=False)
    write_summary(out / "summary.md", groups, common, models)
    write_html(out / "review.html", groups, labels_path, out / "summary.md")
    print(f"\nwrote {out / 'summary.md'}\nwrote {out / 'review.html'}\nthumbs: {thumbs} ({len(rows) * 2} expected)")


if __name__ == "__main__":
    main()
