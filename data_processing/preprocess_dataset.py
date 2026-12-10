"""Clean a recorded LeRobotDataset in one pass: trim idle frames + repair glitched video frames.

    uv run python local/preprocess_dataset.py --src local/so101_earbuds_v2 --dst local/so101_earbuds_v2_clean

Same result as the older three-step pipeline (trim_dataset.py -> glitch_detect.py -> arro_build.py --background
none) that produced so101_earbuds_v3_clean, but every video is decoded and encoded only once, sequentially.

1. Trim: an episode keeps frames from `--pad` frames before the action first moves more than `--thresh` degrees
   away from its first value, to `--pad` frames after it last differs that much from its final value. This drops
   the "waiting for the operator" frames at the start and end, which otherwise teach the policy to stand still.
2. Glitch repair (per camera, on the trimmed frames): a frame is a glitch when it differs from both neighbours much
   more than the neighbours differ from each other (torn / overexposed bands from the USB camera). The score is
   computed over 15 half-overlapping horizontal bands on a small grayscale copy, so a tear in only part of the image
   (even straddling a band boundary) still counts, and runs of up to `--span` bad frames are caught by comparing
   against the nearest frames outside the run. A glitch frame is replaced by the nearest good frame of the same
   camera. Actions and states are never modified.

Writes <dst>/meta/preprocess_report.json (kept range and replaced frames per episode) and, if any glitches were
found, <dst>/meta/glitches.jpg (nearest good frame on top, replaced frame below) to check the detector by eye.
"""

import argparse
import json
import shutil
from pathlib import Path

import av
import cv2
import numpy as np
import pandas as pd

from lerobot.datasets import LeRobotDataset

CAMS = ["observation.images.front", "observation.images.wrist"]
KEYS = ["action", "observation.state", *CAMS]


def trim_range(actions: np.ndarray, thresh: float, pad: int) -> tuple[int, int]:
    n = len(actions)
    moving_from_start = np.abs(actions - actions[0]).max(1) > thresh
    moving_from_end = np.abs(actions - actions[-1]).max(1) > thresh
    first = max(0, int(np.argmax(moving_from_start)) - pad)
    last = min(n, n - int(np.argmax(moving_from_end[::-1])) + pad)
    return first, last


def decode_episode(root: Path, ep: pd.Series, cam: str, fps: int) -> list[np.ndarray]:
    k = f"videos/{cam}/"
    path = root / f"videos/{cam}/chunk-{int(ep[k + 'chunk_index']):03d}/file-{int(ep[k + 'file_index']):03d}.mp4"
    t0, n = float(ep[k + "from_timestamp"]), int(ep["length"])
    out: list[np.ndarray] = []
    with av.open(str(path)) as c:
        s = c.streams.video[0]
        c.seek(int(t0 / s.time_base), stream=s, backward=True)
        for f in c.decode(s):
            if f.time < t0 - 0.5 / fps:
                continue
            out.append(f.to_ndarray(format="rgb24"))
            if len(out) == n:
                break
    assert len(out) == n, f"{path}: decoded {len(out)} of {n} frames"
    return out


def glitch_scores(frames: list[np.ndarray], span: int) -> np.ndarray:
    n = len(frames)
    score = np.zeros(n, dtype=np.float64)
    if n < 3 or span < 1:
        return score

    # (n, 16, 320): 16 half-bands (4 rows each) of a 64x80 grayscale thumbnail per frame;
    # averaging adjacent half-bands yields 15 half-overlapping 8-row bands so tears straddling
    # a band boundary keep their full score.
    g = np.stack(
        [
            cv2.resize(cv2.cvtColor(f, cv2.COLOR_RGB2GRAY), (80, 64), interpolation=cv2.INTER_AREA)
            .astype(np.int16)
            .reshape(16, -1)
            for f in frames
        ],
        axis=0,
    )

    max_d = min(span + 1, n - 1)
    # lag_diff[delta][i] = mean abs diff per overlapping band between frame i and frame i + delta
    lag_diff: list[np.ndarray | None] = [None] * (max_d + 1)
    for delta in range(1, max_d + 1):
        half = np.abs(g[:-delta] - g[delta:]).mean(axis=2)  # (n - delta, 16)
        lag_diff[delta] = 0.5 * (half[:, :-1] + half[:, 1:])  # (n - delta, 15)

    # For every candidate glitch run of length 1..span bracketed by good frames a and b = a + d,
    # score every interior frame t = a + k (1 <= k < d) against (a, b).
    for d in range(2, max_d + 1):
        base = lag_diff[d]
        assert base is not None
        for k in range(1, d):
            left_arr = lag_diff[k]
            right_arr = lag_diff[d - k]
            assert left_arr is not None and right_arr is not None
            left = left_arr[: n - d]  # diff(a, a + k)
            right = right_arr[k : n - d + k]  # diff(a + k, a + d)
            s = (np.minimum(left, right) - base).max(axis=1)
            np.maximum(score[k : n - d + k], s, out=score[k : n - d + k])
    return score


def nearest_good(n: int, bad: list[int]) -> np.ndarray:
    if n <= 0:
        return np.arange(0, dtype=np.int64)
    good = np.setdiff1d(np.arange(n, dtype=np.int64), bad)
    if len(good) == 0:
        return np.arange(n, dtype=np.int64)
    idx = np.arange(n, dtype=np.int64)
    pos = np.searchsorted(good, idx)
    left = np.clip(pos - 1, 0, len(good) - 1)
    right = np.clip(pos, 0, len(good) - 1)
    return np.where(np.abs(idx - good[left]) <= np.abs(good[right] - idx), good[left], good[right])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--src", required=True, help="repo id, e.g. local/so101_earbuds_v2")
    p.add_argument("--dst", required=True, help="repo id of the cleaned copy (overwritten)")
    p.add_argument("--root", default=str(Path.home() / ".cache/huggingface/lerobot"), help="parent of repo dirs")
    p.add_argument("--thresh", type=float, default=3.0, help="trim: degrees of action change that count as moving")
    p.add_argument("--pad", type=int, default=5, help="trim: idle frames kept on each side")
    p.add_argument("--glitch_thresh", type=float, default=25.0, help="glitch score threshold (gray levels)")
    p.add_argument("--span", type=int, default=3, help="longest glitch run (frames) to detect")
    p.add_argument("--no_trim", action="store_true")
    p.add_argument("--no_glitch", action="store_true")
    p.add_argument("--episodes", type=int, nargs="+", help="only these source episodes (for a quick check)")
    args = p.parse_args()

    base = Path(args.root)
    src_root, dst_root = base / args.src, base / args.dst
    info = json.loads((src_root / "meta/info.json").read_text())
    fps = int(info["fps"])
    eps = pd.concat(pd.read_parquet(f) for f in sorted(src_root.glob("meta/episodes/*/*.parquet")))
    eps = eps.set_index("episode_index").sort_index()
    data = pd.concat(pd.read_parquet(f) for f in sorted(src_root.glob("data/*/*.parquet")))
    tasks = pd.read_parquet(src_root / "meta/tasks.parquet")
    task_of = {int(i): t for t, i in zip(tasks.index, tasks["task_index"], strict=True)}

    if dst_root.exists():
        shutil.rmtree(dst_root)
    features = {k: info["features"][k] for k in KEYS}
    dst = LeRobotDataset.create(
        args.dst, fps, features, root=dst_root, robot_type=info.get("robot_type"), image_writer_threads=8
    )

    report: dict = {"src": args.src, "args": vars(args), "episodes": {}}
    hits = []
    total_in = total_out = 0
    for e in args.episodes if args.episodes is not None else eps.index.tolist():
        ep = eps.loc[e]
        rows = data[data["episode_index"] == e].sort_values("frame_index")
        actions = np.stack(rows["action"].to_numpy()).astype(np.float32)
        states = np.stack(rows["observation.state"].to_numpy()).astype(np.float32)
        n = len(rows)
        first, last = (0, n) if args.no_trim else trim_range(actions, args.thresh, args.pad)
        m = last - first

        frames, replaced = {}, {}
        for cam in CAMS:
            fr = decode_episode(src_root, ep, cam, fps)[first:last]
            bad: list[int] = []
            if not args.no_glitch:
                score = glitch_scores(fr, args.span)
                bad = [int(t) for t in np.where(score > args.glitch_thresh)[0]]
            if bad:
                repl = nearest_good(m, bad)
                hits += [(float(score[t]), cam, int(e), t, fr[int(repl[t])], fr[t]) for t in bad]
                frames[cam] = [fr[int(j)] for j in repl]
            else:
                frames[cam] = fr
            replaced[cam] = bad

        for j in range(m):
            dst.add_frame(
                {
                    "action": actions[first + j],
                    "observation.state": states[first + j],
                    **{cam: frames[cam][j] for cam in CAMS},
                    "task": task_of[int(rows["task_index"].iloc[first + j])],
                }
            )
        dst.save_episode()
        total_in, total_out = total_in + n, total_out + m
        report["episodes"][int(e)] = {"frames": n, "kept": [first, last], "glitches": replaced}
        g = ", ".join(f"{c.split('.')[-1]} {len(b)}" for c, b in replaced.items())
        print(f"episode {e}: {n} -> {m} frames (cut {first} start, {n - last} end); glitches replaced: {g}", flush=True)

    dst.finalize()
    tot = {c.split(".")[-1]: sum(len(r["glitches"][c]) for r in report["episodes"].values()) for c in CAMS}
    report["summary"] = {"frames_in": total_in, "frames_out": total_out, "glitches": tot}
    (dst_root / "meta/preprocess_report.json").write_text(json.dumps(report, indent=1))
    if hits:  # contact sheet of 12 hits spread over the score range
        hits.sort(key=lambda h: -h[0])
        sel = hits[:: max(1, len(hits) // 12)][:12]
        size = (sel[0][5].shape[1], sel[0][5].shape[0])  # cameras may differ in resolution
        tiles = []
        for s, cam, e, t, prev, f in sel:
            tile = np.concatenate([cv2.resize(prev, size), cv2.resize(f, size)], 0)
            cv2.putText(tile, f"{cam.split('.')[-1]} ep{e} f{t} s{s:.0f}", (10, 30), 0, 1, (255, 255, 0), 2)
            tiles.append(tile)
        tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % 6)
        sheet = np.concatenate([np.concatenate(tiles[i : i + 6], 1) for i in range(0, len(tiles), 6)], 0)
        cv2.imwrite(str(dst_root / "meta/glitches.jpg"), cv2.cvtColor(sheet[::3, ::3], cv2.COLOR_RGB2BGR))
    print(f"done: {total_in} -> {total_out} frames, glitches replaced {tot} -> {dst_root}")


if __name__ == "__main__":
    main()
