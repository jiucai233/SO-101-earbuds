"""Export rollout episodes as front|wrist side-by-side mp4s with a label and a HOLDING marker.

    uv run python local/export_rollout_clips.py --out ~/Desktop/clips \
        rollout_v23_80k_20261119_194340:4 rollout_v23_80k_20261119_194340:7:"ACT v2+v3"

Each positional arg is <dataset under ~/.cache/huggingface/lerobot/local>:<episode>[:<label>].
HOLDING = gripper commanded closed (action < 8) but still open >= 8, i.e. something is in it.
With --min_hold S, only episodes whose longest hold is >= S seconds are written (ep may be '*' for all).
"""

import argparse
import glob
import json
from pathlib import Path

import av
import cv2
import imageio.v2 as imageio
import numpy as np
import pandas as pd

B = Path.home() / ".cache/huggingface/lerobot/local"


def frames(root: Path, ep: int, cam: str, fps: int) -> list[np.ndarray]:
    eps = pd.concat(pd.read_parquet(f) for f in glob.glob(str(root / "meta/episodes/*/*.parquet")))
    e = eps.set_index("episode_index").loc[ep]
    k = f"videos/{cam}/"
    path = root / f"videos/{cam}/chunk-{int(e[k + 'chunk_index']):03d}/file-{int(e[k + 'file_index']):03d}.mp4"
    t0, n = float(e[k + "from_timestamp"]), int(e["length"])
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
    return out


def longest_hold(state: np.ndarray, action: np.ndarray) -> tuple[np.ndarray, int]:
    hold = (action[:, 5] < 8) & (state[:, 5] >= 8)
    best = cur = 0
    for h in hold:
        cur = cur + 1 if h else 0
        best = max(best, cur)
    return hold, best


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("items", nargs="+")
    p.add_argument("--out", default=str(Path.home() / "Desktop/rollout_clips"))
    p.add_argument("--min_hold", type=float, default=0.0, help="seconds; skip episodes holding less")
    args = p.parse_args()
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)

    for item in args.items:
        name, ep_s, *rest = item.split(":", 2)
        label = rest[0] if rest else name
        root = B / name
        fps = json.loads((root / "meta/info.json").read_text())["fps"]
        d = pd.concat(pd.read_parquet(f) for f in glob.glob(str(root / "data/*/*.parquet"))).sort_values("index")
        eps = sorted(d.episode_index.unique()) if ep_s == "*" else [int(ep_s)]
        for ep in eps:
            g = d[d.episode_index == ep]
            s, a = np.stack(g["observation.state"]), np.stack(g["action"])
            hold, best = longest_hold(s, a)
            if best / fps < args.min_hold:
                continue
            fr = {c: frames(root, ep, f"observation.images.{c}", fps) for c in ["front", "wrist"]}
            n = min(len(fr["front"]), len(fr["wrist"]), len(s))
            video = []
            for i in range(n):
                v = np.concatenate([fr["front"][i], fr["wrist"][i]], 1).copy()
                cv2.rectangle(v, (0, 0), (v.shape[1], 44), (0, 0, 0), -1)
                cv2.putText(v, f"{label}  ep{ep}  t={i / fps:4.1f}s", (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                            (255, 255, 255), 2)
                if hold[i]:
                    cv2.putText(v, "HOLDING", (v.shape[1] - 170, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (80, 220, 120), 2)
                video.append(v)
            f = out / f"{name}_ep{ep}_hold{best / fps:.1f}s.mp4"
            imageio.mimsave(f, video, fps=fps, codec="libx264", quality=7, macro_block_size=8)
            print(f"{f.name}: longest hold {best / fps:.1f}s")


if __name__ == "__main__":
    main()
