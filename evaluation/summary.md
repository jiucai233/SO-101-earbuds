# SO-101 earbuds · 20-episode real-robot ablation

Task: "put the earbuds back to the case" · target 20 episodes/model · hold = longest run of (action[5] < 8 & state[5] >= 8) ≥ 2.0s (grasp proxy) · placement = manual label · CI = Wilson 95%.

| ID | Model | Episodes (Leg+New) | Hold ≥ 2 s (auto total) | Legacy / New hold | Placement (manual) | Unlabeled | Med hold (s) | Eff. FPS |
|---|---|---|---|---|---|---|---|---|
| 01 | ACT · v3 (정제 없음) | 20 / 20 (11+9) | 0/20 (0%, CI 0–16%) | 0/11 / 0/9 | 0/5 (0%, CI 0–43%) | 15 | 0.2 | 29.6 |
| 02 | ACT · v3 (+ 깨진 프레임 복구) | 26 / 20 (15+11) | 1/26 (4%, CI 1–19%) | 1/15 / 0/11 | 0/12 (0%, CI 0–24%) | 14 | 0.2 | 29.6 |
| 03 | ACT · v3 (+ 청크 100→50) | 27 / 20 (12+15) | 2/27 (7%, CI 2–23%) | 1/12 / 1/15 | 0/2 (0%, CI 0–66%) | 25 | 0.3 | 29.1 |
| 04 | ACT · v3 (+ GreenAug) | 20 / 20 (4+16) | 2/20 (10%, CI 3–30%) | 0/4 / 2/16 | 0/2 (0%, CI 0–66%) | 18 | 0.2 | 29.5 |
| 04b | ACT · v3 (+ GreenAug, 청크 50) | 4 / 20 (4+0) | 1/4 (25%, CI 5–70%) | 1/4 / 0/0 | — | 4 | 0.2 | n/a |
| 04c | ACT · v3 (+ GreenMix p6, 청크 50) | 10 / 20 (10+0) | 3/10 (30%, CI 11–60%) | 3/10 / 0/0 | — | 10 | 0.2 | n/a |
| 05 | SmolVLA · v3 | 20 / 20 (3+17) | 1/20 (5%, CI 1–24%) | 0/3 / 1/17 | 0/1 (0%, CI 0–79%) | 19 | 0.2 | 21.7 |
| 06 | π0.5 · v3 (정제 데이터) | 20 / 20 (6+14) | 7/20 (35%, CI 18–57%) | 4/6 / 3/14 | 0/20 (0%, CI 0–16%) | 0 | 0.2 | 25.6 |
| 07 | ACT · v2+v3 (데이터 1.7배) | 20 / 20 (10+10) | 7/20 (35%, CI 18–57%) | 3/10 / 4/10 | 4/20 (20%, CI 8–42%) | 0 | 0.3 | 29.6 |
| 08 | ACT · v2+v3 (카메라 위치 변경) | 20 / 20 (19+1) | 6/20 (30%, CI 15–52%) | 6/19 / 0/1 | 1/6 (17%, CI 3–56%) | 14 | 0.2 | 29.5 |
| 09 | π0.5 · v2+v3 (카메라 위치 변경) | 3 / 20 (2+1) | 0/3 (0%, CI 0–56%) | 0/2 / 0/1 | — | 3 | 0.1 | 27.2 |
| 10c | π0.5 · v3 (hqfang rel 15k) | 12 / 20 (12+0) | 2/12 (17%, CI 5–45%) | 2/12 / 0/0 | — | 12 | 0.1 | n/a |
| 10d | π0.5 · VLA+RL 4k | 5 / 20 (5+0) | 1/5 (20%, CI 4–62%) | 1/5 / 0/0 | — | 5 | 0.2 | n/a |
| 11 | Diffusion · v3 (DDIM 16) | 3 / 20 (0+3) | 0/3 (0%, CI 0–56%) | 0/0 / 0/3 | — | 3 | 0.2 | 25.4 |

Not recorded yet: `10a_pi05_v3_arro`, `10b_pi05_v3_greenaug`

Ended early = fewer than 90% of the model's median frames: → (stop on success), Esc or Ctrl+C all save the partial episode, and it is counted and scored like any other.

## Run conditions

- robot: --robot.type=so101_follower --robot.id=follower --robot.max_relative_target=5; episode 30 s, reset 10 s
- local models: lerobot-rollout episodic on MPS, native n_action_steps (no override); remote pi05: policy_server_rtc on lab 4090 via robot_client_record.py
- no domain randomization or camera cropping at inference; training-time augmentation is as named in the model label
- single rollout seed per model (real robot); the policy seeds of the training runs are not re-logged here

## Checkpoints & datasets

- **01_act_v3_raw** — `outputs/train/act_so101_earbuds_v3/checkpoints/last/pretrained_model` · data: `rollout_ablation20_01_act_v3_raw_20261208_231551`, `rollout_ablation20_01_act_v3_raw_20261209_001220`, `rollout_ablation20_01_act_v3_raw_20261209_001740`, `rollout_act_earbuds_v3_20261030_233641`, `rollout_act_earbuds_v3_20261030_234538`, `rollout_act_earbuds_v3_20261031_000602`, `rollout_act_earbuds_v3_te_20261103_043524`, `rollout_act_v3trim_80k_noTE_20261106_095350`, `rollout_act_v3trim_80k_noTE_20261106_095635`, `rollout_act_v3trim_leadertest_20261105_190606`, `rollout_act_v3trim_noTE_20261105_191650`
- **02_act_v3_clean** — `outputs/train/act_so101_earbuds_v3_clean/checkpoints/080000/pretrained_model` · data: `rollout_ablation20_02_act_v3_clean_20261208_231934`, `rollout_clean_80k_20261107_111344`, `rollout_clean_80k_20261107_113025`, `rollout_clean_80k_20261107_115207`
- **03_act_v3_clean_c50** — `outputs/train/act_so101_earbuds_v3_clean_c50/checkpoints/080000/pretrained_model` · data: `rollout_ablation20_03_act_v3_clean_c50_20261208_232758`, `rollout_clean_c50_50k_20261107_162742`, `rollout_clean_c50_80k_20261107_161438`, `rollout_clean_c50_80k_20261107_161656`
- **04_act_v3_greenaug** — `outputs/train/act_so101_earbuds_v3_greenaug/checkpoints/080000/pretrained_model` · data: `rollout_ablation20_04_act_v3_greenaug_20261208_234038`, `rollout_ablation20_04_act_v3_greenaug_20261209_001855`, `rollout_ablation20_04_act_v3_greenaug_20261209_001930`, `rollout_ablation20_04_act_v3_greenaug_20261209_002219`, `rollout_greenaug_80k_20261107_105919`, `rollout_greenaug_80k_20261107_110209`
- **04b_act_v3_greenaug_c50** — `outputs/train/act_so101_earbuds_v3_greenaug_c50/checkpoints/080000/pretrained_model` · data: `rollout_act_v3_greenaug_c50_te_20261206_002957`, `rollout_act_v3_greenaug_c50_te_20261206_003512`
- **04c_act_v3_greenmix_p6_c50** — `outputs/train/act_so101_earbuds_v3_greenmix_p6_c50/checkpoints/080000/pretrained_model` · data: `rollout_act_greenmix_p6_80k_20261208_203753`, `rollout_act_greenmix_p6_80k_20261208_211815`, `rollout_act_v3_greenmix_p6_80k_20261206_215752`, `rollout_act_v3_greenmix_p6_80k_te_20261206_220104`
- **05_smolvla_v3** — `outputs/train/smolvla_earbuds_v3/checkpoints/last/pretrained_model` · data: `rollout_ablation20_05_smolvla_v3_20261209_002809`, `rollout_ablation20_05_smolvla_v3_20261209_003427`, `rollout_smolvla_earbuds_v3_20261101_055326`, `rollout_smolvla_earbuds_v3_20261101_060827`
- **06_pi05_v3_clean** — `lab:/home/imshen19/lerobot/outputs/train/pi05_so101_earbuds_v3_clean/checkpoints/last/pretrained_model` · serving `--rtc=true --rtc_mode=guided --rtc_execution_horizon=10 --rtc_fixed_delay=6` · data: `rollout_ablation20_06_pi05_v3_clean_20261209_103227`, `rollout_pi05_30k_20261108_101238`, `rollout_pi05_30k_20261108_102114`, `rollout_pi05_v3_30k_recheck_20261120_103655`
- **07_act_v23_clean** — `outputs/train/act_so101_earbuds_v23_clean/checkpoints/080000/pretrained_model` · data: `rollout_ablation20_07_act_v23_clean_20261209_004318`, `rollout_v23_80k_aligned_20261120_104643`
- **08_act_v23_camshift** — `outputs/train/act_so101_earbuds_v23_clean/checkpoints/080000/pretrained_model` · data: `rollout_ablation20_08_act_v23_camshift_20261209_005046`, `rollout_v23_80k_20261119_192911`, `rollout_v23_80k_20261119_194340`
- **09_pi05_v23_camshift** — `lab:/home/imshen19/lerobot/outputs/train/pi05_so101_earbuds_v23_clean/checkpoints/last/pretrained_model` · serving `--rtc=true --rtc_mode=guided --rtc_execution_horizon=10 --rtc_fixed_delay=6` · data: `rollout_ablation20_09_pi05_v23_camshift_20261209_105114`, `rollout_pi05_v23_30k_20261120_103311`
- **10c_pi05_hqfang_rel** — `lab:/home/imshen19/lerobot/outputs/train/pi05_so101_earbuds_v3_greenmix_p6_rel_hqfang/checkpoints/015000/pretrained_model` · serving `--rtc=true --rtc_mode=trained --rtc_execution_horizon=20 --rtc_fixed_delay=6` · data: `rollout_pi05_hqfang_rel_15k_20261208_195514`, `rollout_pi05_hqfang_rel_15k_20261208_200914`
- **10d_pi05_vla_rl** — `lab:/home/imshen19/data/vla_rl_runs/pi05_hqfang_vla_rl/checkpoints/004000/pretrained_model` · serving `--rtc=true --rtc_mode=trained --rtc_execution_horizon=20 --rtc_fixed_delay=6` · data: `rollout_pi05_hqfang_vla_rl_4k_20261208_202622`, `rollout_pi05_hqfang_vla_rl_4k_20261208_203125`
- **11_diffusion_v3** — `outputs/train/diffusion_so101_earbuds_v3/checkpoints/last/pretrained_model` · data: `rollout_ablation20_11_diffusion_v3_20261209_102543`
