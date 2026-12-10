"""Copy a LeRobotDataset, dropping the idle frames at the start and end of every episode.

An episode keeps frames from `pad` frames before the action first moves more than `thresh` degrees
away from its first value, to `pad` frames after it last differs that much from its final value.
"""

import argparse
import shutil
from pathlib import Path

import numpy as np

from lerobot.datasets import LeRobotDataset

USER_KEYS = ["action", "observation.state", "observation.images.front", "observation.images.wrist"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", default="local/so101_earbuds_v3")
    p.add_argument("--dst", default="local/so101_earbuds_v3_trim")
    p.add_argument("--thresh", type=float, default=3.0, help="degrees")
    p.add_argument("--pad", type=int, default=5, help="idle frames to keep on each side")
    args = p.parse_args()

    base = Path.home() / ".cache/huggingface/lerobot"
    src = LeRobotDataset(args.src, root=base / args.src)
    dst_root = base / args.dst
    if dst_root.exists():
        shutil.rmtree(dst_root)
    features = {k: src.meta.features[k] for k in USER_KEYS}
    dst = LeRobotDataset.create(
        args.dst, src.meta.fps, features, root=dst_root, robot_type=src.meta.robot_type, image_writer_threads=8
    )

    actions = np.stack(src.hf_dataset["action"])
    eps = src.meta.episodes
    kept = 0
    for e in range(src.meta.total_episodes):
        lo, hi = int(eps["dataset_from_index"][e]), int(eps["dataset_to_index"][e])
        a = actions[lo:hi]
        moving_from_start = np.abs(a - a[0]).max(1) > args.thresh
        moving_from_end = np.abs(a - a[-1]).max(1) > args.thresh
        first = max(0, int(np.argmax(moving_from_start)) - args.pad)
        last = min(len(a), len(a) - int(np.argmax(moving_from_end[::-1])) + args.pad)
        for i in range(lo + first, lo + last):
            item = src[i]
            frame = {k: item[k] for k in ["action", "observation.state"]}
            for cam in ["observation.images.front", "observation.images.wrist"]:
                frame[cam] = (item[cam].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
            frame["task"] = item["task"]
            dst.add_frame(frame)
        dst.save_episode()
        kept += last - first
        print(f"episode {e}: {hi - lo} -> {last - first} frames (cut {first} at start, {hi - lo - last} at end)", flush=True)
    dst.finalize()
    print(f"done: {len(actions)} -> {kept} frames -> {dst_root}")


if __name__ == "__main__":
    main()
