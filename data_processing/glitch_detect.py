"""Find corrupted video frames (torn / overexposed bands) in a LeRobotDataset by temporal consistency.

A frame is suspect when it differs from both neighbours much more than the neighbours differ from each other.
Works over 15 half-overlapping horizontal bands so a glitch confined to part of the image (even straddling a
band boundary) still scores high. Handles glitches up to --span frames long by comparing against the nearest
frames outside the run.
Writes <out>.json: {camera: {episode: [frame indices within episode]}} and a contact sheet of the top hits.
"""

import argparse
import glob
import json
from pathlib import Path

import av
import cv2
import numpy as np
import pandas as pd


def frames(root: str, eps: pd.DataFrame, e: int, cam: str, fps: int = 30) -> list[np.ndarray]:
    r = eps.loc[e]
    k = f"videos/{cam}/"
    path = f"{root}/videos/{cam}/chunk-{int(r[k + 'chunk_index']):03d}/file-{int(r[k + 'file_index']):03d}.mp4"
    t0, n = float(r[k + "from_timestamp"]), int(r["length"])
    out: list[np.ndarray] = []
    with av.open(path) as c:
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


def glitch_scores(fr: list[np.ndarray], span: int = 3) -> np.ndarray:
    n = len(fr)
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
            for f in fr
        ],
        axis=0,
    )

    max_d = min(span + 1, n - 1)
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
            left = left_arr[: n - d]
            right = right_arr[k : n - d + k]
            s = (np.minimum(left, right) - base).max(axis=1)
            np.maximum(score[k : n - d + k], s, out=score[k : n - d + k])
    return score


def scan_episode(fr: list[np.ndarray], span: int = 3, thresh: float = 25.0) -> tuple[np.ndarray, list[int]]:
    score = glitch_scores(fr, span)
    bad = [int(t) for t in np.where(score > thresh)[0]]
    return score, bad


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
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--cams", nargs="+", default=["observation.images.front", "observation.images.wrist"])
    p.add_argument("--thresh", type=float, default=25.0, help="band score threshold (gray levels)")
    p.add_argument("--span", type=int, default=3)
    p.add_argument("--out", default="glitches")
    args = p.parse_args()

    root = args.root
    fps = int(json.loads((Path(root) / "meta/info.json").read_text())["fps"])
    eps = pd.concat(
        pd.read_parquet(f) for f in sorted(glob.glob(f"{root}/meta/episodes/*/*.parquet"))
    ).set_index("episode_index")

    result, hits = {}, []
    for cam in args.cams:
        result[cam] = {}
        for e in eps.index:
            fr = frames(root, eps, int(e), cam, fps)
            score, bad = scan_episode(fr, args.span, args.thresh)
            result[cam][int(e)] = bad
            if bad:
                repl = nearest_good(len(fr), bad)
                hits += [(float(score[t]), cam, int(e), t, fr[t], fr[int(repl[t])]) for t in bad]
            print(f"{cam.split('.')[-1]} ep {int(e)}: {len(bad)} suspect frames {bad[:12]}", flush=True)

    with open(f"{args.out}.json", "w") as f:
        json.dump(result, f)
    tot = {c: sum(len(v) for v in result[c].values()) for c in result}
    print("total suspect frames:", tot, " of", int(eps["length"].sum()), "per camera")
    hits.sort(key=lambda h: -h[0])
    sel = hits[:: max(1, len(hits) // 12)][:12] if hits else []
    if sel:
        size = (sel[0][4].shape[1], sel[0][4].shape[0])  # cameras may differ in resolution
        tiles = []
        for s, cam, e, t, f, prev in sel:
            tile = np.concatenate([cv2.resize(prev, size), cv2.resize(f, size)], 0)
            cv2.putText(tile, f"{cam.split('.')[-1]} ep{e} f{t} s{s:.0f}", (10, 30), 0, 1, (255, 255, 0), 2)
            tiles.append(tile)
        rows = [np.concatenate(tiles[i : i + 6], 1) for i in range(0, len(tiles), 6)]
        w = max(r.shape[1] for r in rows)
        rows = [np.pad(r, ((0, 0), (0, w - r.shape[1]), (0, 0))) for r in rows]
        cv2.imwrite(f"{args.out}.jpg", cv2.cvtColor(np.concatenate(rows, 0)[::3, ::3], cv2.COLOR_RGB2BGR))


if __name__ == "__main__":
    main()
