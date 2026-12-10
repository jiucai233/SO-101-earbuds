"""Copy a LeRobotDataset with optional ARRO/GreenAug front-camera masking, glitch repair, and anchor-based pause capping.

Sequential PyAV decoding keeps full 50-episode builds under ~1 minute.
Masks (<masks>/ep{e:03d}.npz) and glitch indices (<glitches>.json) are looked up by original source episode frame index `j`
before dropping pause-capped frames, keeping SAM2 masks 100% frame-aligned.
"""

from __future__ import annotations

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
USER_KEYS = ["action", "observation.state", *CAMS]
DRIVE_MASKS = Path.home() / "Library/CloudStorage/GoogleDrive-imshen19@gmail.com/My Drive/lerobot/arro_masks"


def load_masks(path: Path) -> np.ndarray:
    z = np.load(path)
    shape = tuple(int(s) for s in z["shape"])
    return np.unpackbits(z["masks"], axis=-1, count=shape[-1]).astype(bool).reshape(shape)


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


def pause_keep_indices(actions: np.ndarray, pause_cap: int, pause_thresh: float) -> list[int]:
    """Anchor-based pause capping: while max|actions[j] - anchor| < pause_thresh, keep at most `pause_cap` frames."""
    if pause_cap <= 0 or len(actions) == 0:
        return list(range(len(actions)))
    kept = [0]
    anchor = actions[0]
    run_len = 1
    for j in range(1, len(actions)):
        if np.abs(actions[j] - anchor).max() < pause_thresh:
            run_len += 1
            if run_len <= pause_cap:
                kept.append(j)
        else:
            anchor = actions[j]
            run_len = 1
            kept.append(j)
    return kept


TEXTURES: list[Path] = []


def make_background(h: int, w: int, kind: str, rng: np.random.Generator) -> np.ndarray:
    if kind == "texture":
        for _ in range(5):
            raw = cv2.imread(str(TEXTURES[int(rng.integers(len(TEXTURES)))]))
            if raw is not None and raw.shape[0] >= 16 and raw.shape[1] >= 16:
                break
        else:
            return np.zeros((h, w, 3), np.uint8)
        img = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)
        th, tw = img.shape[:2]
        s = float(rng.uniform(0.5, 1.0)) * min(th / h, tw / w)
        ch, cw = max(8, int(h * s)), max(8, int(w * s))
        y = int(rng.integers(0, max(1, th - ch + 1)))
        x = int(rng.integers(0, max(1, tw - cw + 1)))
        interp = cv2.INTER_LINEAR if (ch < h or cw < w) else cv2.INTER_AREA
        return cv2.resize(img[y : y + ch, x : x + cw], (w, h), interpolation=interp)
    bg = np.zeros((h, w, 3), np.uint8)
    if kind == "grid":
        bg[::40] = 255
        bg[:, ::40] = 255
    return bg


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--src", default="local/so101_earbuds_v3_trim")
    p.add_argument("--dst", default="local/so101_earbuds_v3_arro")
    p.add_argument("--root", default=str(Path.home() / ".cache/huggingface/lerobot"))
    p.add_argument("--masks", default=str(DRIVE_MASKS))
    p.add_argument(
        "--background",
        choices=["black", "grid", "texture", "none"],
        default="black",
        help="texture = GreenAug-Rand (needs --textures); none = no masking (clean + glitch/pause fix only)",
    )
    p.add_argument("--textures", help="folder of texture images, searched recursively (e.g. DTD)")
    p.add_argument("--texture_prob", type=float, default=1.0, help="share of frames that get a texture; rest keep real scene")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--dilate", type=int, default=5, help="grow masks by this many pixels to keep object edges")
    p.add_argument("--glitches", help="json from glitch_detect.py; bad frames are replaced by the nearest good one")
    p.add_argument("--pause_cap", type=int, default=0, help="max consecutive stationary frames kept per pause (0 = off)")
    p.add_argument("--pause_thresh", type=float, default=1.2, help="degrees from pause anchor to count as moving again")
    p.add_argument("--preview", default=str(Path.home() / "Desktop/arro_dataset_preview.jpg"))
    args = p.parse_args()

    rng = np.random.default_rng(args.seed)
    if args.background == "texture":
        TEXTURES.extend(sorted(tp for tp in Path(args.textures).rglob("*") if tp.suffix.lower() in {".jpg", ".jpeg", ".png"}))
        assert TEXTURES, f"no images in {args.textures}"
        print(f"{len(TEXTURES)} textures", flush=True)

    base = Path(args.root)
    src_root, dst_root = base / args.src, base / args.dst
    info = json.loads((src_root / "meta/info.json").read_text())
    fps = int(info["fps"])
    eps = pd.concat(pd.read_parquet(f) for f in sorted(src_root.glob("meta/episodes/*/*.parquet")))
    eps = eps.set_index("episode_index").sort_index()
    data = pd.concat(pd.read_parquet(f) for f in sorted(src_root.glob("data/*/*.parquet")))
    tasks = pd.read_parquet(src_root / "meta/tasks.parquet")
    task_of = {int(i): t for t, i in zip(tasks.index, tasks["task_index"], strict=True)}

    n_eps = len(eps)
    use_masks = args.background != "none"
    missing = [e for e in eps.index if use_masks and not (Path(args.masks) / f"ep{int(e):03d}.npz").exists()]
    assert not missing, f"no masks for episodes {missing} in {args.masks}"

    if dst_root.exists():
        shutil.rmtree(dst_root)
    features = {k: info["features"][k] for k in USER_KEYS}
    dst = LeRobotDataset.create(
        args.dst, fps, features, root=dst_root, robot_type=info.get("robot_type"), image_writer_threads=8
    )
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * args.dilate + 1,) * 2) if args.dilate else None
    glitches = json.loads(Path(args.glitches).read_text()) if args.glitches else {}

    previews = []
    total_in = total_out = 0
    for e in eps.index.tolist():
        ep = eps.loc[e]
        rows = data[data["episode_index"] == e].sort_values("frame_index")
        actions = np.stack(rows["action"].to_numpy()).astype(np.float32)
        states = np.stack(rows["observation.state"].to_numpy()).astype(np.float32)
        n = len(rows)
        if use_masks:
            masks = load_masks(Path(args.masks) / f"ep{int(e):03d}.npz")
            assert len(masks) == n, (e, len(masks), n)

        raw_imgs = {c: decode_episode(src_root, ep, c, fps) for c in CAMS}
        src_idx = {c: nearest_good(n, glitches.get(c, {}).get(str(int(e)), [])) for c in CAMS}
        n_fixed = sum(int((src_idx[c] != np.arange(n)).sum()) for c in CAMS)

        kept_j = pause_keep_indices(actions, args.pause_cap, args.pause_thresh)
        kept_share = []
        mid_k = len(kept_j) // 2
        for k_pos, j in enumerate(kept_j):
            front_raw = raw_imgs["observation.images.front"][int(src_idx["observation.images.front"][j])]
            wrist_raw = raw_imgs["observation.images.wrist"][int(src_idx["observation.images.wrist"][j])]
            frame = {
                "action": actions[j],
                "observation.state": states[j],
                "observation.images.front": front_raw,
                "observation.images.wrist": wrist_raw,
                "task": task_of[int(rows["task_index"].iloc[j])],
            }
            if args.background == "none" or (args.background == "texture" and rng.random() >= args.texture_prob):
                dst.add_frame(frame)
                continue
            keep = masks[int(src_idx["observation.images.front"][j])].any(0).astype(np.uint8)
            if kernel is not None:
                keep = cv2.dilate(keep, kernel)
            keep_b = keep.astype(bool)[..., None]
            masked_front = np.where(keep_b, front_raw, make_background(*front_raw.shape[:2], args.background, rng))
            frame["observation.images.front"] = masked_front
            kept_share.append(keep_b.mean())
            if k_pos == mid_k and int(e) % 10 == 0:
                previews.append(np.concatenate([front_raw, masked_front], 0))
            dst.add_frame(frame)

        dst.save_episode()
        total_in += n
        total_out += len(kept_j)
        kept_str = f", kept {np.mean(kept_share) * 100:.1f}% front px" if kept_share else ""
        print(
            f"episode {int(e)}: {n} -> {len(kept_j)} frames (pause-dropped {n - len(kept_j)}), "
            f"{n_fixed} glitch frames replaced{kept_str}",
            flush=True,
        )

    dst.finalize()
    if previews and args.preview:
        Path(args.preview).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(args.preview, cv2.cvtColor(np.concatenate(previews, 1)[::2, ::2], cv2.COLOR_RGB2BGR))
    print(f"done: {total_in} -> {total_out} frames ({100 * total_out / max(1, total_in):.1f}%) -> {dst_root}", flush=True)


if __name__ == "__main__":
    main()
