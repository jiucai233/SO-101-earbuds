# Reproducibility Guide: Data Preparation, Training, and Evaluation

This guide documents how to reproduce the environment, data preprocessing, model training, Async + RTC serving, and physical evaluation reported in [`report/SO-101-earbuds-report.pdf`](../report/SO-101-earbuds-report.pdf).

> **Dataset naming note:** For clarity, the technical report and README refer to the first 33-episode session, second 50-episode session, and merged 83-episode corpus as `v1`, `v2`, and `v1+v2`. In the code, configs (`evaluation/models.json`), and training directories below, the internal LeRobot dataset IDs corresponding to these sessions are `so101_earbuds_v2` (`v1`), `so101_earbuds_v3` (`v2`), and `so101_earbuds_v23_clean` (`v1+v2`).

## 1. Environment Setup

Clone `huggingface/lerobot` at base commit `e595b790` and apply the local deployment fixes:

```bash
git clone https://github.com/huggingface/lerobot.git
cd lerobot
git checkout e595b790
git apply /path/to/SO-101-earbuds/inference_and_fixes/lerobot_mps_camera_fixes.patch

# Install full dependencies (includes peft for merge_pi05_lora.py)
uv sync --locked --extra all
```

Copy the helper scripts into `lerobot/local/` and replace the RTC server module:

```bash
mkdir -p local
cp /path/to/SO-101-earbuds/data_processing/*.py local/
cp /path/to/SO-101-earbuds/data_processing/arro_prompts.json local/
cp /path/to/SO-101-earbuds/inference_and_fixes/robot_client_record.py local/
cp /path/to/SO-101-earbuds/inference_and_fixes/policy_server_rtc.py src/lerobot/async_inference/policy_server_rtc.py
```

Optional dependency for running `data_processing/arro_sam2.py` (background mask extraction on CUDA):

```bash
uv pip install git+https://github.com/facebookresearch/sam2.git
```

## 2. Datasets, Textures, and Pretrained Model Links

- **Teleoperation Datasets (`v1` 33 eps, `v2` 50 eps, combined `v1+v2` 83 eps):** Recorded locally on a 6-DoF SO-101 leader-follower setup (`so101_follower`, 30 Hz, dual 640x480 RGB cameras `front` and `wrist`, task prompt `"put the earbuds back to the case"`).
  Public copies on the Hugging Face Hub (LeRobot v3.0 format):
  | Report name | Hugging Face dataset | Internal ID used below |
  |---|---|---|
  | `v1` (33 eps, raw) | https://huggingface.co/datasets/jiucai233/so101_earbuds_v1 | `local/so101_earbuds_v2` |
  | `v2` (50 eps, raw) | https://huggingface.co/datasets/jiucai233/so101_earbuds_v2 | `local/so101_earbuds_v3` |
  | `v2` clean + `p6` (50 eps) | https://huggingface.co/datasets/jiucai233/so101_earbuds_v2_clean_p6 | `local/so101_earbuds_v3_clean_p6` |

  Download them under the internal IDs so every command in this guide works unchanged:
  ```bash
  L=~/.cache/huggingface/lerobot/local
  hf download jiucai233/so101_earbuds_v1 --repo-type dataset --local-dir $L/so101_earbuds_v2
  hf download jiucai233/so101_earbuds_v2 --repo-type dataset --local-dir $L/so101_earbuds_v3
  hf download jiucai233/so101_earbuds_v2_clean_p6 --repo-type dataset --local-dir $L/so101_earbuds_v3_clean_p6
  ```
  The merged `v1+v2` set (`local/so101_earbuds_v23_clean`) is not uploaded; rebuild it from the two raw sets (Section 3).
- **Pretrained Policy Weights (Hugging Face Hub):**
  - SmolVLA base: https://huggingface.co/lerobot/smolvla_base
  - $\pi_{0.5}$ base: https://huggingface.co/lerobot/pi05_base
  - $\pi_{0.5}$ SO-100/101 relative-action checkpoint (`hqfang`): https://huggingface.co/hqfang/pi05-so100_101
- **Auxiliary Vision Assets (for optional background randomization in `data_processing/`):**
  - SAM 2 (`facebook/sam2`): https://github.com/facebookresearch/sam2
  - Describable Textures Dataset (DTD): https://www.robots.ox.ac.uk/~vgg/data/dtd/

## 3. Data Collection and Preprocessing

### Recording Demonstrations (`v1` / `v2`)
Replace the serial port paths with your local SO-101 follower and leader ports:

```bash
uv run lerobot-record \
  --robot.type=so101_follower --robot.id=follower --robot.port=/dev/tty.usbmodem_FOLLOWER \
  --teleop.type=so101_leader --teleop.id=leader --teleop.port=/dev/tty.usbmodem_LEADER \
  --robot.cameras='{front: {type: opencv, index_or_path: 0, width: 640, height: 480, fps: 30}, wrist: {type: opencv, index_or_path: 1, width: 640, height: 480, fps: 30}}' \
  --dataset.repo_id=local/so101_earbuds_v3 \
  --dataset.single_task="put the earbuds back to the case" \
  --dataset.episode_time_s=60 --dataset.num_episodes=50
```

### Boundary Trimming & 15-Band USB Glitch Repair
```bash
uv run python local/preprocess_dataset.py \
  --src local/so101_earbuds_v3 \
  --dst local/so101_earbuds_v3_clean \
  --thresh 1.0 --pad 10 --glitch_thresh 25.0 --span 4
```

### Building the merged `v1+v2` dataset
Clean both sessions with the same command, then merge them with LeRobot's dataset editor:

```bash
L=~/.cache/huggingface/lerobot/local
uv run python local/preprocess_dataset.py --src local/so101_earbuds_v2 --dst local/so101_earbuds_v2_clean
uv run python local/preprocess_dataset.py --src local/so101_earbuds_v3 --dst local/so101_earbuds_v3_clean
uv run lerobot-edit-dataset --new_repo_id=local/so101_earbuds_v23_clean --operation.type=merge \
  "--operation.repo_ids=[local/so101_earbuds_v2_clean,local/so101_earbuds_v3_clean]" \
  "--operation.roots=[$L/so101_earbuds_v2_clean,$L/so101_earbuds_v3_clean]"
```

### Post-Grasp Pause Capping (`p6`, Anchor Threshold $1.2^\circ$) & Optional Background Augmentation
`trim_dataset.py` handles boundary trimming; `p6` pause capping and optional ARRO / GreenAug compositing are performed by `arro_build.py`:

```bash
# Detect glitches only -> writes glitches.json (+ glitches.jpg for visual check); --root is the dataset directory
uv run python local/glitch_detect.py --root ~/.cache/huggingface/lerobot/local/so101_earbuds_v3_trim --out glitches

# Build clean + pause-capped (K=6 frames, anchor delta < 1.2 deg) dataset
uv run python local/arro_build.py \
  --src local/so101_earbuds_v3_trim \
  --dst local/so101_earbuds_v3_clean_p6 \
  --background none \
  --glitches glitches.json \
  --pause_cap 6 \
  --pause_thresh 1.2
```

For optional SAM 2 mask extraction and DTD texture compositing (`GreenMix p6`), run `local/arro_sam2.py` (uses `local/arro_prompts.json`) followed by `local/arro_build.py --background texture --texture_prob 0.5 --textures /path/to/dtd/images` (see also [`training/run_act_v3_greenmix_p6.sh`](run_act_v3_greenmix_p6.sh)).

## 4. Model Training

### ACT (`v1+v2`, NVIDIA RTX 4090 GPU, 80k steps)
```bash
uv run lerobot-train \
  --dataset.repo_id=local/so101_earbuds_v23_clean \
  --dataset.image_transforms.enable=true \
  --policy.type=act \
  --policy.chunk_size=100 \
  --policy.n_action_steps=100 \
  --policy.optimizer_lr=1e-5 \
  --policy.device=cuda \
  --policy.push_to_hub=false \
  --batch_size=8 \
  --steps=80000 \
  --seed=1000 \
  --output_dir=outputs/train/act_so101_earbuds_v23_clean
```

### SmolVLA (`v2`, Mac MPS, 10k steps)
```bash
uv run lerobot-train \
  --dataset.repo_id=local/so101_earbuds_v3 \
  --dataset.image_transforms.enable=true \
  --policy.type=smolvla \
  --policy.pretrained_path=lerobot/smolvla_base \
  --rename_map='{"observation.images.front": "observation.images.camera1", "observation.images.wrist": "observation.images.camera2"}' \
  --policy.optimizer_lr=1e-4 \
  --policy.device=mps \
  --policy.push_to_hub=false \
  --batch_size=16 \
  --steps=10000 \
  --seed=1000 \
  --output_dir=outputs/train/smolvla_earbuds_v3
```

### Diffusion Policy (`v2 clean+p6`, NVIDIA RTX 4090 GPU, 40k steps, DDIM 16)
```bash
uv run lerobot-train \
  --dataset.repo_id=local/so101_earbuds_v3_clean_p6 \
  --dataset.image_transforms.enable=true \
  --policy.type=diffusion \
  --policy.n_obs_steps=2 \
  --policy.horizon=64 \
  --policy.n_action_steps=32 \
  --policy.num_inference_steps=16 \
  --policy.crop_shape='[441, 588]' \
  --policy.optimizer_lr=1e-4 \
  --policy.device=cuda \
  --policy.push_to_hub=false \
  --batch_size=32 \
  --steps=40000 \
  --seed=1000 \
  --output_dir=outputs/train/diffusion_so101_earbuds_v3
```

### $\pi_{0.5}$ Finetuning (`v2 clean`, NVIDIA RTX 4090 GPU, 30k steps)
```bash
uv run lerobot-train \
  --dataset.repo_id=local/so101_earbuds_v3_clean \
  --policy.type=pi05 \
  --policy.pretrained_path=lerobot/pi05_base \
  --policy.dtype=bfloat16 \
  --policy.train_expert_only=true \
  --policy.gradient_checkpointing=true \
  --policy.device=cuda \
  --policy.push_to_hub=false \
  --batch_size=8 \
  --steps=30000 \
  --seed=1000 \
  --output_dir=outputs/train/pi05_so101_earbuds_v3_clean
```

## 5. Real-Robot Deployment & Evaluation

### Local Synchronous Execution (ACT, SmolVLA, Diffusion on MPS)
To skip training, the evaluated ACT `v1+v2` checkpoint is on the Hub: replace the `--policy.path` below with `--policy.path=jiucai233/act_so101_earbuds_v1v2` (https://huggingface.co/jiucai233/act_so101_earbuds_v1v2).

Note: `lerobot-rollout` requires `--dataset.repo_id` to start with `rollout_`.

```bash
HF_HUB_OFFLINE=1 uv run lerobot-rollout \
  --strategy.type=episodic \
  --device=mps --policy.device=mps \
  --policy.path=outputs/train/act_so101_earbuds_v23_clean/checkpoints/080000/pretrained_model \
  --robot.type=so101_follower --robot.id=follower --robot.port=/dev/tty.usbmodem_FOLLOWER --robot.max_relative_target=5 \
  --robot.cameras='{front: {type: opencv, index_or_path: 0, width: 640, height: 480, fps: 30}, wrist: {type: opencv, index_or_path: 1, width: 640, height: 480, fps: 30}}' \
  --dataset.repo_id=local/rollout_act_v23_clean \
  --dataset.num_episodes=20 --dataset.episode_time_s=30 --dataset.reset_time_s=10 \
  --dataset.single_task="put the earbuds back to the case"
```

### Remote Async + RTC Execution for $\pi_{0.5}$
```bash
# 1. On remote RTX 4090 host (`lab`):
python -m lerobot.async_inference.policy_server_rtc \
  --host=127.0.0.1 --fps=30 --port=8091 \
  --rtc=true --rtc_mode=guided --rtc_execution_horizon=10 --rtc_fixed_delay=6

# 2. On Mac connected to SO-101: forward SSH port & run client
ssh -L 8091:127.0.0.1:8091 lab
uv run python local/robot_client_record.py \
  --server_address=127.0.0.1:8091 \
  --policy_type=pi05 --policy_device=cuda \
  --pretrained_name_or_path=outputs/train/pi05_so101_earbuds_v3_clean/checkpoints/last/pretrained_model \
  --actions_per_chunk=50 --chunk_size_threshold=0.6 --aggregate_fn_name=latest_only \
  --robot.type=so101_follower --robot.id=follower --robot.port=/dev/tty.usbmodem_FOLLOWER --robot.max_relative_target=5 \
  --robot.cameras='{front: {type: opencv, index_or_path: 0, width: 640, height: 480, fps: 30}, wrist: {type: opencv, index_or_path: 1, width: 640, height: 480, fps: 30}}' \
  --task="put the earbuds back to the case" \
  --repo_id=local/rollout_pi05_v3_clean \
  --num_episodes=20 --episode_time_s=30 --reset_time_s=10
```

### Automated Rollout Orchestration & Scoring (`evaluation/`)
Set `LEROBOT_REPO` to your `lerobot` checkout when running from this repository (and pass `--out` to avoid overwriting the committed benchmark logs):

```bash
LEROBOT_REPO=/path/to/lerobot SO101_PORT=/dev/tty.usbmodem_FOLLOWER \
  uv run python evaluation/run_ablation.py --run 07_act_v23_clean --dry_run

LEROBOT_REPO=/path/to/lerobot \
  uv run python evaluation/score_ablation.py --out /tmp/ablation_out
```
