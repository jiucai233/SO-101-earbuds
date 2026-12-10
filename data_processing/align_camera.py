"""Live camera view with a reference frame from a training dataset blended on top, to put a camera back where it was.

    uv run python local/align_camera.py                      # front camera (index 0) vs so101_earbuds_v3 ep0
    uv run python local/align_camera.py --cam 0 --dataset so101_earbuds_v3 --episode 5

Keys: a / d  less / more reference   e  toggle edge overlay   n  next reference episode   q / Esc  quit
"diff" is the mean gray-level difference to the reference (smaller is better; the arm and objects never match
exactly, so look for the minimum while moving the camera, and for the table edge / wall lining up).
Stop any rollout that uses the camera first.
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from export_rollout_clips import B, frames  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cam", type=int, default=0)
    p.add_argument("--dataset", default="so101_earbuds_v3")
    p.add_argument("--camera_key", default="observation.images.front")
    p.add_argument("--episode", type=int, default=0)
    args = p.parse_args()

    def ref(ep: int) -> np.ndarray:
        return cv2.cvtColor(frames(B / args.dataset, ep, args.camera_key, 30)[0], cv2.COLOR_RGB2BGR)

    ep, r = args.episode, ref(args.episode)
    cap = cv2.VideoCapture(args.cam)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, r.shape[1])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, r.shape[0])
    alpha, edges = 0.5, False
    while True:
        ok, f = cap.read()
        if not ok:
            print(f"cannot read camera {args.cam}")
            break
        f = cv2.resize(f, (r.shape[1], r.shape[0]))
        if edges:
            e = cv2.Canny(cv2.cvtColor(r, cv2.COLOR_BGR2GRAY), 60, 150)
            v = f.copy()
            v[e > 0] = (0, 255, 255)
        else:
            v = cv2.addWeighted(f, 1 - alpha, r, alpha, 0)
        diff = np.abs(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(int) - cv2.cvtColor(r, cv2.COLOR_BGR2GRAY)).mean()
        cv2.putText(v, f"{args.dataset} ep{ep}  ref {alpha:.1f}  diff {diff:.1f}", (10, 25), 0, 0.7, (0, 255, 0), 2)
        cv2.imshow("align (q quit)", v)
        k = cv2.waitKey(1) & 0xFF
        if k in (ord("q"), 27):
            break
        if k == ord("a"):
            alpha = max(0.0, alpha - 0.1)
        if k == ord("d"):
            alpha = min(1.0, alpha + 0.1)
        if k == ord("e"):
            edges = not edges
        if k == ord("n"):
            ep += 1
            try:
                r = ref(ep)
            except KeyError:
                ep, r = args.episode, ref(args.episode)
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
