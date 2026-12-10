"""SAM2 masks for ARRO (front camera): follower, case, earbud1, earbud2. Script version of the Colab notebook.

Run on a CUDA box:  python arro_sam2.py --root data/so101_earbuds_v3_trim --prompts arro_prompts.json --out masks
Finished episodes (<out>/ep{e:03d}.npz) are skipped. --limit N --bench only times the first N frames of one episode.
"""

import argparse
import glob
import json
import os
import shutil
import tempfile
import time

import av
import cv2
import numpy as np
import pandas as pd
import torch
from sam2.sam2_video_predictor import SAM2VideoPredictor

OBJ = ["follower", "case", "earbud1", "earbud2"]

p = argparse.ArgumentParser()
p.add_argument("--root", required=True)
p.add_argument("--prompts", required=True)
p.add_argument("--out", required=True)
p.add_argument("--model", default="facebook/sam2.1-hiera-tiny")
p.add_argument("--seg", type=int, default=250, help="frames per SAM2 session; 0 = whole episode in one session")
p.add_argument("--offload", action="store_true", help="offload video/state to CPU (the slow Colab setting)")
p.add_argument("--amp", action="store_true", help="bfloat16 autocast")
p.add_argument("--episodes", type=int, nargs="*")
p.add_argument("--limit", type=int, default=0)
p.add_argument("--bench", action="store_true", help="time only, do not save")
args = p.parse_args()

R = args.root
os.makedirs(args.out, exist_ok=True)
prompts = json.load(open(args.prompts))
eps = pd.concat(pd.read_parquet(f) for f in sorted(glob.glob(f"{R}/meta/episodes/*/*.parquet"))).set_index("episode_index")
pred = SAM2VideoPredictor.from_pretrained(args.model, device="cuda")
T: dict[str, float] = {}


def tick(name, t0):
    T[name] = T.get(name, 0) + time.time() - t0


def episode_frames(e):
    r = eps.loc[e]
    k = "videos/observation.images.front/"
    path = f"{R}/videos/observation.images.front/chunk-{int(r[k + 'chunk_index']):03d}/file-{int(r[k + 'file_index']):03d}.mp4"
    t0, n = float(r[k + "from_timestamp"]), int(r["length"])
    out = []
    with av.open(path) as c:
        s = c.streams.video[0]
        c.seek(int(t0 / s.time_base), stream=s, backward=True)
        for f in c.decode(s):
            if f.time < t0 - 0.5 / 30:
                continue
            out.append(f.to_ndarray(format="rgb24"))
            if len(out) == n:
                break
    assert len(out) == n, (e, len(out), n)
    return out


def track(frames, pr):
    n, (h, w) = len(frames), frames[0].shape[:2]
    seg = args.seg or n
    masks = np.zeros((n, len(OBJ), h, w), bool)
    start, prev = 0, None
    d = tempfile.mkdtemp()
    while True:
        end = min(start + seg, n)
        t = time.time()
        shutil.rmtree(d)
        os.makedirs(d)
        for j in range(start, end):
            cv2.imwrite(f"{d}/{j - start:05d}.jpg", cv2.cvtColor(frames[j], cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
        tick("jpeg", t)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.amp):
            t = time.time()
            st = pred.init_state(video_path=d, offload_video_to_cpu=args.offload, offload_state_to_cpu=args.offload)
            tick("init_state", t)
            t = time.time()
            for oid, name in enumerate(OBJ):
                if prev is None:
                    pts = np.array(pr[name], np.float32)
                    pred.add_new_points_or_box(st, frame_idx=0, obj_id=oid, points=pts, labels=np.ones(len(pts), np.int32))
                elif prev[oid].any():
                    pred.add_new_mask(st, frame_idx=0, obj_id=oid, mask=prev[oid])
            tick("prompt", t)
            t = time.time()
            for fi, oids, logits in pred.propagate_in_video(st):
                m = (logits[:, 0] > 0).cpu().numpy()
                for oid, mm in zip(oids, m):
                    masks[start + fi, oid] = mm
            tick("propagate", t)
            pred.reset_state(st)
        if end == n:
            shutil.rmtree(d)
            return masks
        prev, start = masks[end - 1], end - 1


todo = args.episodes if args.episodes else sorted(int(k) for k in prompts)
for e in todo:
    dst = f"{args.out}/ep{e:03d}.npz"
    if os.path.exists(dst) and not args.bench:
        continue
    T.clear()
    t_all = time.time()
    t = time.time()
    frames = episode_frames(e)
    if args.limit:
        frames = frames[: args.limit]
    tick("decode", t)
    masks = track(frames, prompts[str(e)])
    if not args.bench:
        t = time.time()
        tmp = dst + ".tmp.npz"
        np.savez_compressed(tmp, masks=np.packbits(masks, axis=-1), shape=np.array(masks.shape))
        os.replace(tmp, dst)
        keep = masks.any(1)
        sel = np.linspace(0, len(frames) - 1, 6).astype(int)
        tiles = [np.concatenate([frames[k], frames[k] * keep[k][..., None]], 0) for k in sel]
        cv2.imwrite(dst.replace(".npz", ".jpg"), cv2.cvtColor(np.concatenate(tiles, 1)[::2, ::2], cv2.COLOR_RGB2BGR))
        tick("save", t)
    total = time.time() - t_all
    parts = "  ".join(f"{k} {v:.1f}s" for k, v in T.items())
    print(f"ep {e}: {len(frames)} frames, {len(frames) / total:.1f} fps  [{parts}]", flush=True)
