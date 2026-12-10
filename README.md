# Real-Robot Imitation Learning for Putting Wireless Earbuds Back into a Charging Case on SO-101

**Yingjun Shen** · *Visual Information Analysis (2026) — Final Project Technical Report* · December 9, 2026

> **Quick Links:** [Full 7-Page PDF Technical Report](report/SO-101-earbuds-report.pdf) · [LaTeX Source](report/main.tex) · [Reproducibility & Training Commands](training/train_commands.md) · [Evaluation Results CSV](evaluation/scores.csv)

---

## Abstract

We report the data collection, preprocessing, model training, deployment engineering, and physical robot evaluation for a compact manipulation task: picking up dark wireless earbuds and placing them back into an open charging case using a 6-DoF SO-101 follower arm with dual $640 \times 480$ RGB cameras at 30 Hz. On physical hardware, two dark anti-slip circular pads on the inner fingertips mimic earbuds in the wrist camera view, while shared-hub USB transfers corrupt $\approx 0.7\%$ of front camera frames and teleoperators leave idle pauses before lifting. We collect two teleoperation sessions (`v1`, 33 episodes; `v2`, 50 episodes), clean the data with boundary trimming, 15-band glitch replacement, and 6-frame pause capping, and train four policy families in LeRobot: ACT, SmolVLA, Diffusion Policy, and $\pi_{0.5}$ served remotely with Asynchronous Inference and Real-Time Chunking (Async + RTC). We also fix redundant per-tick observation preprocessing on Apple Silicon (MPS), OpenCV stall crashes, idle-reset camera polling, and a warmup latency lock in the RTC server, raising live ACT control from 11–18 Hz to 29.1–29.6 Hz. Across 160 aligned core episodes ($n=20$ per model across 8 main configurations, within 220 total recorded rollouts), ACT trained on the combined multi-session dataset (`v1+v2`, 83 episodes) achieves the strongest real-robot performance with **7/20 (35%, 95% CI 18–57%)** sustained grasps and **4/20 (20%, 95% CI 8–42%)** verified case placements, and maintains **6/20 (30%)** grasps with **1/20 (5%)** verified placement after moving the overhead camera, outperforming single-session clean `v2` ACT (**1/20, 5%** grasp; **0/20, 0%** placement), SmolVLA (**1/20, 5%**), and $\pi_{0.5}$ with Async + RTC (**7/20, 35%** grasp; **0/20, 0%** placement).

---

## 1. Introduction

This technical report documents an end-to-end real-robot study of visuomotor manipulation on a low-cost 6-DoF SO-101 leader-follower arm tasked with *"put the earbuds back to the case."* While open-source imitation learning frameworks such as LeRobot [1] make it straightforward to train policies including Action Chunking Transformers (ACT) [2], Diffusion Policy [3], SmolVLA [4], and $\pi_{0.5}$ [5, 6], sub-centimeter insertion with small dark objects remains challenging on real commodity hardware.

![Figure 1: Physical hardware and sensing challenges on SO-101](report/figures/fig1_task_challenges.jpg)
*Figure 1: Physical hardware and sensing challenges on SO-101. (a) Overhead `front` camera (640x480): black earbuds span roughly 25 px next to the open dark charging case. (b) `wrist` camera showing the two ~17 mm circular matte-black anti-slip pads attached to the inner jaw tips. (c) Real USB frame tearing/green-band corruption (right half, frame 880) alongside its nearest-good repaired neighbor (left half, frame 878).*

In our setup, four concrete difficulties limit closed-loop reliability (Figure 1):

1. **Small, low-contrast targets:** Each matte-black earbud spans only $\approx 25\text{ px}$ in the overhead `front` image, and the charging case slots are also dark.
2. **Gripper jaw pads:** Two $\approx 17\text{ mm}$ circular matte-black rubber anti-slip pads ($3.5\text{ mm}$ thick) attached to the inner jaw tips reduce maximum opening to $\le 33\%$ ($\approx 0.47\text{–}0.50\text{ rad}$) and look visually similar to an earbud inside the close-range `wrist` camera view.
3. **Recording artifacts:** Dual $640 \times 480$ UVC cameras sharing a USB bus produce green or torn horizontal bands on $\approx 0.7\%$ of `front` frames, while human teleoperators pause before lifting after closing the gripper.
4. **Real-time control bottlenecks:** Unoptimized local Apple Silicon (MPS) preprocessing, transient OpenCV timeouts, and conservative latency estimation on remote GPU servers degrade closed-loop execution unless fixed directly in the control stack.

---

## 2. Data Collection

All demonstrations were collected on a 6-DoF SO-101 follower arm (`so101_follower`) teleoperated manually using an SO-101 leader arm at 30 Hz. Each timestep records a 6-dimensional joint state vector (`observation.state`: five arm joints in degrees plus normalized gripper opening on a 0–100 scale), the corresponding 6-dimensional leader target action (`action`), and two synchronized $640 \times 480$ RGB images at 30 fps:

- **`front`:** Overhead third-person camera covering the earbuds, charging case, and workspace.
- **`wrist`:** Eye-in-hand camera mounted above the follower gripper viewing the jaw tips and target object.

| Dataset Version | Episodes | Total Frames | Avg/Ep | Notes |
|---|---:|---:|---:|---|
| `v1` (raw session 1) | 33 | 36,609 | 1,017 | Rear desk, broader poses, 5–8 cm `front` shift |
| `v2` (raw session 2) | 50 | 40,085 | 802 | Forward desk, tighter clustering (`elbow` std $3.9^\circ$) |
| `v2` (trimmed) | 50 | 33,046 | 661 | Removed static start/end waiting frames |
| `v2` (clean + `p6`) | 50 | 27,200 | 544 | USB glitch repair + 6-frame pause capping |
| `v1+v2` (clean) | 83 | 62,695 | 755 | Merged multi-session demos ($1.66\times$ `v2` eps) |

*Table 1: Summary of real-robot demonstration datasets collected via teleoperation.*

We collected two main teleoperation sessions with complementary spatial distributions (Table 1):

- **Dataset `v1` (33 episodes, 36,609 frames):** Earbuds were placed toward the rear half of the desk with wider initial arm pose variation (`shoulder_lift` std $25.4^\circ$). Relative to `v2`, the overhead `front` camera was positioned 5–8 cm differently.
- **Dataset `v2` (50 episodes, 40,085 frames):** Earbuds were placed in the forward wood-desk area beside a gray mat, with tighter initial pose clustering (`elbow` std $3.9^\circ$). Because of the uniform single-session setup, most baselines trained solely on `v2` before testing whether mixing `v1+v2` (83 episodes) improved physical robustness.

**Data availability:** both raw sessions and the cleaned `v2` set are public on the Hugging Face Hub: [`jiucai233/so101_earbuds_v1`](https://huggingface.co/datasets/jiucai233/so101_earbuds_v1), [`jiucai233/so101_earbuds_v2`](https://huggingface.co/datasets/jiucai233/so101_earbuds_v2), [`jiucai233/so101_earbuds_v2_clean_p6`](https://huggingface.co/datasets/jiucai233/so101_earbuds_v2_clean_p6). The merged `v1+v2` set is rebuilt from the two raw sessions (see [`training/train_commands.md`](training/train_commands.md)). The best policy (ACT `v1+v2`, 80k steps, configuration `07`) is published at [`jiucai233/act_so101_earbuds_v1v2`](https://huggingface.co/jiucai233/act_so101_earbuds_v1v2), so the demo can be run without retraining.

---

## 3. Data Preprocessing

Raw teleoperation recordings contain idle boundary pauses, corrupted USB camera frames, and motionless post-grasp waits that degrade policy training. We apply a three-stage preprocessing pipeline (`data_processing/preprocess_dataset.py`, `data_processing/glitch_detect.py`):

1. **Boundary idle trimming:** Removing static operator waiting periods at the start and end of each episode trims `v2` from 40,085 to 33,046 frames across 50 episodes.
2. **USB glitch detection and repair:** Dual $640 \times 480$ UVC streams sharing a USB bus corrupt $\approx 0.7\%$ of `front` frames with green blocks or torn horizontal bands (Figure 1c). We evaluate grayscale thumbnails partitioned into 15 overlapping horizontal bands $b \in \{1, \dots, 15\}$ across clean neighbor pairs $(a, a+d)$:

$$S(t) = \max_{d,\; k=t-a}\; \max_{b \in \{1..15\}} \left( \min\big(\Delta_b(a, t),\, \Delta_b(t, a+d)\big) - \Delta_b(a, a+d) \right)$$

where $\Delta_b(i,j)$ is the mean absolute intensity difference in band $b$. Frames exceeding $S(t) > 25$ gray levels are replaced per camera with the nearest clean frame while leaving state and action trajectories unchanged.

3. **Post-grasp pause capping (`p6`):** Kinematic analysis of `v2` shows teleoperators paused for 16–20 frames after closing the gripper before lifting. Because single-frame policies ($n_{\text{obs}} = 1$) stall when replanning inside zero-motion plateaus, `arro_build.py --pause_cap 6` caps contiguous near-static segments ($\max_j |a_{t,j} - a_{\text{anchor},j}| < 1.2^\circ$) to 6 frames (0.2 s), reducing `v2` from 33,046 to 27,200 frames while preserving gripper settling.

We also evaluated background replacement on `v2` using SAM 2 foreground masks [7] with either neutral masking (ARRO) or Describable Textures Dataset [8] backgrounds during training (GreenAug / GreenMix `p6`). Because neither yielded any verified case placements, our primary analysis focuses on cleaned real demonstrations (`v2` vs. `v1+v2`).

---

## 4. Models, Training, and Local Deployment

### 4.1 Evaluated Policy Architectures

We compare four visuomotor policy families in LeRobot [1] on physical SO-101 hardware (Table 2):

1. **ACT [2]:** Dual ResNet-18 [9] encoders with a Conditional VAE transformer predicting chunks of $H = 100$ or $H = 50$ actions from $n_{\text{obs}} = 1$, trained from scratch for 80k steps (raw-`v2` baseline on Apple Silicon MPS; cleaned, augmented and `v1+v2` variants on an RTX 4090, all with LeRobot's default image augmentation) using masked L1 action reconstruction and CVAE KL regularization ($\beta = 10$).
2. **SmolVLA [4]:** Compact Vision-Language-Action (VLA) model predicting 50-step chunks from $n_{\text{obs}} = 1$ via conditional flow-matching velocity MSE, finetuned on `v2` (from [`lerobot/smolvla_base`](https://huggingface.co/lerobot/smolvla_base)) and run locally on MPS.
3. **Diffusion Policy [3]:** Dual ResNet-18 encoders with SpatialSoftmax [10] and an 89.2M-parameter 1D UNet ($n_{\text{obs}} = 2$, $H = 64$, execution length 32), trained for 40k steps (batch size 32) on an NVIDIA RTX 4090 using $\epsilon$-prediction MSE on cleaned `v2` (`p6`) with color/affine augmentation and DDIM [11] inference (100 training / 16 denoising steps) on MPS.
4. **$\pi_{0.5}$ [5, 6]:** 4.1B-parameter VLA pairing a PaliGemma backbone with a flow-matching action expert ($H = 50$, 10 denoising steps), finetuned on an RTX 4090 using flow-matching velocity MSE for 30k steps on cleaned `v2` and `v1+v2` (plus supplementary 15k relative-action from [`hqfang/pi05-so100_101`](https://huggingface.co/hqfang/pi05-so100_101) and 4k RL-finetuned variants).

| Policy | Architecture | Training | $n_{\text{obs}}$ | Chunk ($H$/exec) | Inference | Mode |
|---|---|---|---:|---:|---|---|
| ACT | ResNet-18 + CVAE Transformer | 80k, scratch (MPS / 4090) | 1 | 100 or 50 | Mac MPS | Sync |
| SmolVLA | Compact VLM + Flow Matching | Finetuned on `v2` | 1 | 50 | Mac MPS | Sync |
| Diffusion Policy | Dual ResNet-18 + UNet (89.2M) | 40k, 4090 (`bs=32`) | 2 | 64 / 32 (DDIM 16) | Mac MPS | Sync |
| $\pi_{0.5}$ | PaliGemma + Flow-Matching Expert | 30k (15k rel), 4090 | 1 | 50 | 4090 → Mac | Async + RTC |

*Table 2: Model architectures, training setups, and deployment modes evaluated on the SO-101 robot.*

### 4.2 Local MPS Inference and Camera Fixes

Synchronous 30 Hz execution on macOS initially throttled to 11–18 Hz and aborted on transient camera delays. Engineering fixes stabilized local deployment ([`inference_and_fixes/lerobot_mps_camera_fixes.patch`](inference_and_fixes/lerobot_mps_camera_fixes.patch)):

- **Pop-tick preprocessing skip:** Every 30 Hz control tick previously preprocessed dual $640 \times 480$ images and uploaded tensors to MPS even when popping an action from the queue. Reusing cached observations when per-tick updates are unnecessary preserves full updates for Diffusion ($n_{\text{obs}} = 2$) while cutting ACT pop-only tick latency from **2.60–2.86 ms** to **0.58–0.59 ms** (Figure 2a) and lifting live ACT throughput to **29.1–29.6 Hz**.
- **Camera timeout and reset guards:** Extending OpenCV frame-age checks with a bounded $2\times$ grace window prevents encoding CPU spikes from aborting episodes, and disabling camera polling during passive between-episode resets eliminates idle stalls.

On Apple Silicon MPS, ACT computes a chunk in $\approx 42\text{ ms}$ ($1.4\text{ ms/tick}$ amortized), well within the 33.3 ms budget, whereas the 89.2M-parameter Diffusion Policy takes **185.8 ms** per 32-step chunk ($9.0\text{ ms/tick}$ amortized, Figure 2b), causing $\approx 0.19\text{ s}$ synchronous pauses because LeRobot does not implement real-time chunking for Diffusion.

![Figure 2: Mac MPS inference latency measurements](report/figures/fig5b_mps_latency.png)
*Figure 2: Mac MPS inference latency measurements (300 timed ticks after warmup). (a) Pop-tick skipping reduces ACT pop-only tick latency from 2.59–2.86 ms to 0.58–0.59 ms while leaving $n_{\text{obs}}=2$ policies unchanged. (b) Chunk compute vs. amortized mean cost per tick against the 33.3 ms (30 Hz) budget.*

---

## 5. Asynchronous Inference and Real-Time Chunking (Async + RTC)

Because the 4.1B-parameter $\pi_{0.5}$ model cannot run at 30 Hz on local MPS, we deploy it across a remote RTX 4090 GPU server ([`inference_and_fixes/policy_server_rtc.py`](inference_and_fixes/policy_server_rtc.py)) and the local robot controller ([`inference_and_fixes/robot_client_record.py`](inference_and_fixes/robot_client_record.py)) using Asynchronous Inference with Real-Time Chunking [12]:

1. **SSH-tunneled client-server loop:** The RTX 4090 server runs policy inference over gRPC while the local Mac client connects via an SSH port-forwarded tunnel at 30 Hz. Once 60% of the active 50-step chunk is consumed, the client prefetches the next chunk in the background under a latest-only policy, masking 140–180 ms steady-state round-trip latency without pausing robot motion.
2. **Guided vs. Trained RTC:** To keep trajectories smooth across asynchronous chunk handoffs, RTC conditions denoising on the committed prefix of the outgoing chunk [12]. Standard 30k-step $\pi_{0.5}$ checkpoints run in inference-time *Guided* mode (10-step execution horizon), whereas relative-action variants trained with delay masking run in *Trained* mode (20-step horizon, up to 15-step training delay) with prefix re-anchoring against current joint states.
3. **Warmup latency lock fix:** The server's latency tracker originally took the global all-time maximum delay, letting the initial 6.27 s CUDA warmup lock delay compensation at 15 steps (0.50 s) for the entire session. Overriding delay compensation to 6 steps ($\approx 0.20\text{ s}$) restores accurate steady-state alignment.

---

## 6. Evaluation Protocol and Real-Robot Results

### 6.1 How Evaluation Was Conducted

All physical rollouts follow a uniform protocol: 30 s episode limit, 10 s operator reset, 30 Hz control, and $5^\circ$ per-tick joint delta clamping (`evaluation/run_ablation.py`, `evaluation/score_ablation.py`). Each core configuration targets 20 episodes, combining vetted legacy rollouts and December backfill runs recorded under identical workspace geometry. Performance is measured with two complementary metrics and 95% Wilson confidence intervals [13]:

1. **Grasp Hold $\ge 2.0\text{ s}$ (automatic):** Computed from state-action logs as the longest contiguous window where the policy commands full closure (`action[:, 5] < 8`) while the physical jaw remains propped open by a captured earbud (`state[:, 5] >= 8`).
2. **Verified Placement (manual video inspection):** Synchronized `front` and `wrist` videos are reviewed frame-by-frame to confirm that an earbud lands inside the open charging case and stays seated through episode end.

| ID | Model / Configuration | Eps (Leg+New) | Hold ≥ 2s (95% CI) | Leg / New Hold | Placement (n=20) | Eff. FPS |
|---|---|---:|---:|---:|---:|---:|
| 01 | ACT · `v2` (raw, uncleaned) | 20 (11+9) | 0/20 (0%, 0–16%) | 0/11 / 0/9 | 0/20 (0%, 0–16%) | 29.6 |
| 02 | ACT · `v2` (+ glitch repair) | 20 (15+5) | 1/20 (5%, 1–24%) | 1/15 / 0/5 | 0/20 (0%, 0–16%) | 29.6 |
| 03 | ACT · `v2` (+ chunk 100→50) | 20 (12+8) | 2/20 (10%, 3–30%) | 1/12 / 1/8 | 0/20 (0%, 0–16%) | 29.1 |
| 04 | ACT · `v2` (+ GreenAug) | 20 (4+16) | 2/20 (10%, 3–30%) | 0/4 / 2/16 | 0/20 (0%, 0–16%) | 29.5 |
| 05 | SmolVLA · `v2` | 20 (3+17) | 1/20 (5%, 1–24%) | 0/3 / 1/17 | 0/20 (0%, 0–16%) | 21.7 |
| 06 | $\pi_{0.5}$ · `v2` (clean, guided RTC) | 20 (6+14) | 7/20 (35%, 18–57%) | 4/6 / 3/14 | 0/20 (0%, 0–16%) | 25.6 |
| **07** | **ACT · `v1+v2` (1.7× data, clean)** | **20 (10+10)** | **7/20 (35%, 18–57%)** | **3/10 / 4/10** | **4/20 (20%, 8–42%)** | **29.6** |
| 08 | ACT · `v1+v2` (shifted front cam) | 20 (19+1) | 6/20 (30%, 15–52%) | 6/19 / 0/1 | 1/20 (5%, 1–24%) | 29.5 |

*Table 3: Aligned 20-episode real-robot benchmark across all 8 completed configurations (160 episodes total). Configurations `02` and `03` use their chronological first 20 of 26 and 27 recorded episodes, respectively. All episodes with Hold $\ge 2.0\text{ s}$ and all 20 episodes of `06`–`07` were manually video-inspected; remaining episodes had `max_hold <= 0.83 s` (0 placements).*

![Figure 3: Aligned 20-episode real-robot ablation summary](report/figures/fig3_ablation_chart.png)
*Figure 3: Aligned 20-episode real-robot ablation summary ($n=20$ per model). `07 ACT v1+v2` ties $\pi_{0.5}$ on grasp hold (7/20 = 35%) while achieving the only consistent case placements (4/20 = 20%, plus 1/20 = 5% under camera shift in `08`). Error bars denote 95% Wilson confidence intervals.*

### 6.2 Real-Robot Results

Table 3 and Figure 3 summarize all 8 aligned 20-episode evaluations (160 core episodes within 220 total recorded rollouts):

1. **Single-session `v2` ACT improves slightly with cleaning, but fails insertion:** Glitch repair (`02`: 1/20 hold vs. raw `01`: 0/20), chunk shortening (`03`: 2/20), and GreenAug (`04`: 2/20) modestly raise grasp rates, yet every `v2`-only configuration finishes at 0/20 placements.
2. **Multi-session `v1+v2` ACT delivers the best physical performance:** `07` (`ACT v1+v2`) achieves **7/20 (35%)** grasp holds and **4/20 (20%)** verified case placements (Figure 4). Under physical overhead camera displacement (`08`), it retains **6/20 (30%)** holds and **1/20 (5%)** placement.
3. **$\pi_{0.5}$ matches ACT on grasp hold but fails placement:** After initial optimism on the first 6 trials (4/6 holds), full 20-episode evaluation of `06` stabilized at **7/20 (35%)** holds and **0/20 (0%)** placements due to premature mid-air releases.
4. **SmolVLA and preliminary / supplementary runs:** SmolVLA (`05`) reached **1/20 (5%)** holds and **0/20 (0%)** placements at 21.7 Hz effective FPS. Across smaller partial runs outside the 20-episode cohort, preliminary Diffusion Policy (0/3 holds at 25.4 Hz), shifted-camera $\pi_{0.5}$ (0/3), `GreenAug c50` (1/4), `GreenMix p6 c50` (3/10), relative-action $\pi_{0.5}$ (2/12), and `VLA+RL` $\pi_{0.5}$ (1/5) did not complete full 20-episode testing.

Notably, offline open-loop MAE did not predict physical success: on `v2` demonstrations, `ACT v2` attained lower offline error ($1.84^\circ$ approach, $1.50^\circ$ grasp) than `ACT v1+v2` ($2.14^\circ$, $1.84^\circ$), and Diffusion Policy reduced horizon-32 training error from $4.15^\circ$ (10k steps) to $0.96^\circ$ (40k steps). In closed-loop execution, however, the pose and camera diversity of `v1+v2` proved decisive.

![Figure 4: Verified closed-loop insertion by 07 ACT v1+v2](report/figures/fig4_success_sequence.jpg)
*Figure 4: Verified closed-loop insertion by `07 ACT v1+v2` (`ep5`). Top row: `front` camera (repaired); bottom row: `wrist` camera. The arm approaches ($t=3.0\text{ s}$), grasps the earbud ($t=6.7\text{ s}$), transports it over the open case ($t=10.0\text{ s}$), and seats it inside the slot ($t=11.0\text{ s}$), illuminating the charging LED.*

---

## 7. Conclusion and Limitations

Combining multi-session teleoperation data (`v1+v2`) with deterministic frame/pause preprocessing and real-time MPS control fixes yielded consistent physical earbud grasping (**35%**) and repeatable case insertion (**20%**) on a 6-DoF SO-101 arm, outperforming single-session ACT, SmolVLA, and $\pi_{0.5}$ with Async + RTC.

Three limitations govern current performance: (1) placement remains at 20% (95% CI 8–42%) due to $\approx 25\text{ px}$ visual targets and dark rubber jaw pads mimicking earbuds in wrist views; (2) demonstrations follow one dominant left-to-right layout without miss-recovery trajectories; and (3) Diffusion Policy and shifted-camera $\pi_{0.5}$ remain limited to $n=3$ preliminary trials pending faster Diffusion inference and full 20-episode evaluation.

---

## References

1. Remi Cadene et al., *LeRobot: State-of-the-art machine learning for real-world robotics in PyTorch*, https://github.com/huggingface/lerobot, 2024.
2. Tony Z. Zhao et al., *Learning fine-grained bimanual manipulation with low-cost hardware*, RSS, 2023.
3. Cheng Chi et al., *Diffusion policy: Visuomotor policy learning via action diffusion*, RSS, 2023.
4. Mustafa Shukor et al., *SmolVLA: A vision-language-action model for affordable and efficient robotics*, arXiv:2506.01844, 2025.
5. Kevin Black et al., *$\pi_0$: A vision-language-action flow model for general robot control*, arXiv:2410.24164, 2024.
6. Physical Intelligence et al., *$\pi_{0.5}$: A vision-language-action model with open-world generalization*, arXiv:2504.16054, 2025.
7. Nikhila Ravi et al., *SAM 2: Segment anything in images and videos*, ICLR, 2025.
8. Mircea Cimpoi et al., *Describing textures in the wild*, CVPR, 2014.
9. Kaiming He et al., *Deep residual learning for image recognition*, CVPR, 2016.
10. Chelsea Finn et al., *Deep spatial autoencoders for visuomotor learning*, ICRA, 2016.
11. Jiaming Song et al., *Denoising diffusion implicit models*, ICLR, 2021.
12. Kevin Black, Manuel Y. Galliker, and Sergey Levine, *Real-time execution of action chunking flow policies*, arXiv:2506.07339, 2025.
13. Edwin B. Wilson, *Probable inference, the law of succession, and statistical inference*, JASA, 1927.

---

## Repository Structure & Quick Reproduction

```text
SO-101-earbuds/
├── README.md                                  # Full technical report rendered for GitHub
├── report/
│   ├── SO-101-earbuds-report.pdf              # Compiled 7-page technical report PDF
│   ├── main.tex, refs.bib, generate_figures.py
│   └── figures/                               # Report figures (PDF, PNG, JPG)
├── data_processing/
│   ├── preprocess_dataset.py                  # Idle trimming + 15-band USB glitch repair
│   ├── glitch_detect.py                       # Band-based UVC frame tear scoring
│   ├── trim_dataset.py                        # Episode start/end boundary trimming
│   ├── arro_build.py                          # Pause capping (p6) + optional ARRO/GreenAug build
│   └── arro_sam2.py, arro_prompts.json, align_camera.py, export_rollout_clips.py
├── training/
│   ├── train_commands.md                      # Exact setup, links, training & rollout commands
│   ├── run_act_v3_greenmix_p6.sh
│   └── merge_pi05_lora.py
├── inference_and_fixes/
│   ├── lerobot_mps_camera_fixes.patch         # SyncInferenceEngine, OpenCVCamera, reset-loop fixes
│   ├── policy_server_rtc.py                   # Remote Async + RTC gRPC policy server
│   └── robot_client_record.py                 # Local 30 Hz Async + RTC client & recorder
└── evaluation/
    ├── run_ablation.py                        # Automated rollout runner
    ├── score_ablation.py                      # Automatic Hold >= 2s + manual video labeling
    └── registry.py, models.json, labels.json, runs.jsonl, scores.csv, summary.md
```

See [`training/train_commands.md`](training/train_commands.md) for step-by-step commands to apply the LeRobot patch, fetch base weights from Hugging Face, preprocess recordings, train policies, launch Async + RTC serving, and reproduce the 20-episode evaluation.
