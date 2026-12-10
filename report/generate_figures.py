"""Generate publication figures for the SO-101 earbuds LaTeX technical report.

Every number and image comes strictly from verified datasets, summaries, and Ticket-007/008 outputs.
"""

import json
import math
import shutil
import sys
from pathlib import Path

import av
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, "/Users/jiucai/my_codes/lerobot/local")
import glitch_detect as gd

REPO = Path("/Users/jiucai/my_codes/lerobot")
FIG_DIR = REPO / "local/tech_report/figures"
SCRATCH = Path("/Users/jiucai/.gemini/antigravity/brain/5a69b6a7-060b-4d86-9a3b-bec6cdda5c1e/scratch/report_figs")
FIG_DIR.mkdir(parents=True, exist_ok=True)
SCRATCH.mkdir(parents=True, exist_ok=True)

CACHE = Path.home() / ".cache/huggingface/lerobot/local"


def get_font(size: int = 20):
    candidates = [
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
    ]
    for p in candidates:
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


def add_banner(img: Image.Image, text: str, font) -> Image.Image:
    im = img.copy()
    draw = ImageDraw.Draw(im)
    bbox = draw.textbbox((0, 0), text, font=font)
    th = bbox[3] - bbox[1]
    pad = 8
    draw.rectangle([0, 0, im.width, th + 2 * pad], fill=(18, 18, 18))
    draw.text((10, pad - bbox[1]), text, fill=(248, 248, 248), font=font)
    return im


def build_fig1():
    """(a) Front view ~25px earbuds, (b) Wrist view circular jaw pads, (c) UVC glitch vs repaired."""
    front = Image.open(REPO / "local/diag_out/check_so101_earbuds_v3_front.jpg").convert("RGB")
    wrist = Image.open(REPO / "local/diag_out/check_rollout_act_v3_greenmix_p6_8_wrist.jpg").convert("RGB")

    # Extract raw glitch frame 880 vs clean frame 878 from ep5
    ds = CACHE / "rollout_ablation20_07_act_v23_clean_20261209_004318"
    metas = pd.concat(
        [pd.read_parquet(f) for f in sorted((ds / "meta/episodes").glob("chunk-*/*.parquet"))],
        ignore_index=True,
    ).set_index("episode_index")
    fr = gd.frames(str(ds), metas, 5, "observation.images.front", 30)
    glitch_im = Image.fromarray(fr[880])
    clean_im = Image.fromarray(fr[878])

    # Create diagonal or top/bottom split comparison for panel (c): top clean, bottom glitch
    w, h = 480, 360
    front_r = front.resize((w, h), Image.Resampling.LANCZOS)
    wrist_r = wrist.resize((w, h), Image.Resampling.LANCZOS)
    g_r = glitch_im.resize((w, h), Image.Resampling.LANCZOS)
    c_r = clean_im.resize((w, h), Image.Resampling.LANCZOS)

    # Panel (c): Left half = Repaired (frame 878), Right half = Corrupted UVC frame (frame 880)
    panel_c = Image.new("RGB", (w, h))
    panel_c.paste(c_r.crop((0, 0, w // 2, h)), (0, 0))
    panel_c.paste(g_r.crop((w // 2, 0, w, h)), (w // 2, 0))
    dc = ImageDraw.Draw(panel_c)
    dc.line([(w // 2, 0), (w // 2, h)], fill=(255, 220, 40), width=3)

    font = get_font(18)
    small = get_font(15)

    # Annotate panel (a): highlight earbuds and case with dark pill labels
    da = ImageDraw.Draw(front_r)
    da.rectangle([135, 240, 200, 282], outline=(255, 220, 40), width=3)
    da.rectangle([205, 228, 265, 288], outline=(80, 210, 255), width=3)
    da.rectangle([118, 286, 210, 308], fill=(18, 18, 18))
    da.text((122, 288), "~25 px buds", fill=(255, 220, 40), font=small)
    da.rectangle([216, 290, 258, 312], fill=(18, 18, 18))
    da.text((220, 292), "case", fill=(80, 210, 255), font=small)

    # Annotate panel (b): circular black pads
    db = ImageDraw.Draw(wrist_r)
    db.rectangle([175, 240, 305, 325], outline=(255, 220, 40), width=3)
    db.rectangle([156, 214, 306, 236], fill=(18, 18, 18))
    db.text((160, 216), "Circular black pads", fill=(255, 220, 40), font=small)

    # Annotate panel (c)
    dc.rectangle([10, h - 32, 86, h - 8], fill=(18, 18, 18))
    dc.text((14, h - 29), "Repaired", fill=(120, 255, 140), font=small)
    dc.rectangle([w // 2 + 8, h - 32, w // 2 + 138, h - 8], fill=(18, 18, 18))
    dc.text((w // 2 + 12, h - 29), "UVC Green Tear", fill=(255, 220, 40), font=small)

    pa = add_banner(front_r, "(a) Front Camera (640x480)", font)
    pb = add_banner(wrist_r, "(b) Wrist Camera & Gripper Pads", font)
    pc = add_banner(panel_c, "(c) USB Frame Glitch vs. Repair", font)

    gap = 10
    canvas = Image.new("RGB", (3 * w + 2 * gap, h), (255, 255, 255))
    canvas.paste(pa, (0, 0))
    canvas.paste(pb, (w + gap, 0))
    canvas.paste(pc, (2 * (w + gap), 0))
    canvas.save(FIG_DIR / "fig1_task_challenges.jpg", quality=92)
    canvas.save(SCRATCH / "fig1_task_challenges.jpg", quality=92)


def build_fig2():
    """(a) Original v3 front frame, (b) GreenMix DTD texture frame, (c) v2 vs v3 camera overlay."""
    orig = Image.open(REPO / "local/diag_out/check_so101_earbuds_v3_front.jpg").convert("RGB")
    gm_grid = Image.open(REPO / "local/diag_out/gm_frames_0_3.jpg").convert("RGB")
    # Extract the second tile from gm_frames_0_3.jpg (cobweb DTD background)
    gw, gh = gm_grid.size
    tile_w = gw // 4
    gm_tex = gm_grid.crop((tile_w, 0, 2 * tile_w, gh))
    v23 = Image.open(REPO / "local/diag_out/v2_vs_v3_cam.jpg").convert("RGB")

    w, h = 480, 360
    font = get_font(18)
    pa = add_banner(orig.resize((w, h), Image.Resampling.LANCZOS), "(a) Clean v3 Frame", font)
    pb = add_banner(gm_tex.resize((w, h), Image.Resampling.LANCZOS), "(b) GreenMix DTD Background", font)
    pc = add_banner(v23.resize((w, h), Image.Resampling.LANCZOS), "(c) v2 vs. v3 Viewpoint Shift", font)

    gap = 10
    canvas = Image.new("RGB", (3 * w + 2 * gap, h), (255, 255, 255))
    canvas.paste(pa, (0, 0))
    canvas.paste(pb, (w + gap, 0))
    canvas.paste(pc, (2 * (w + gap), 0))
    canvas.save(FIG_DIR / "fig2_data_augmentations.jpg", quality=92)
    canvas.save(SCRATCH / "fig2_data_augmentations.jpg", quality=92)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float, float]:
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return 100 * p, 100 * max(0.0, c - h), 100 * min(1.0, c + h)


def build_fig3():
    """20-episode ablation bar chart: Hold >= 2s (%) with Wilson 95% CI vs Placement (%)."""
    rows = [
        ("01 ACT v2 (raw)", 0, 20, 0, 20),
        ("02 ACT v2 (clean)", 1, 20, 0, 20),
        ("03 ACT v2 (chunk 50)", 2, 20, 0, 20),
        ("04 ACT v2 (GreenAug)", 2, 20, 0, 20),
        ("05 SmolVLA v2", 1, 20, 0, 20),
        ("06 Pi0.5 v2 (clean)", 7, 20, 0, 20),
        ("07 ACT v1+v2 (best)", 7, 20, 4, 20),
        ("08 ACT v1+v2 (cam shift)", 6, 20, 1, 20),
    ]

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#D1D5DB",
        "axes.linewidth": 0.8,
        "xtick.color": "#374151",
        "ytick.color": "#111827",
    })

    labels = [r[0] for r in rows]
    y = np.arange(len(rows))
    h_vals, h_lo, h_hi, p_vals = [], [], [], []
    for _, hk, hn, pk, pn in rows:
        m, lo, hi = wilson(hk, hn)
        h_vals.append(m)
        h_lo.append(m - lo)
        h_hi.append(hi - m)
        p_vals.append(100.0 * pk / pn if pn else 0.0)

    fig, ax = plt.subplots(figsize=(7.2, 3.8), dpi=300)
    bar_h = 0.36

    b1 = ax.barh(
        y - bar_h / 2, h_vals, height=bar_h, xerr=[h_lo, h_hi],
        capsize=2.5, error_kw={"elinewidth": 1.0, "ecolor": "#4B5563"},
        color="#2563EB", edgecolor="#1E40AF", linewidth=0.5, alpha=0.90,
        label="Grasp Hold >= 2s (%, Wilson 95% CI)"
    )
    b2 = ax.barh(
        y + bar_h / 2, p_vals, height=bar_h,
        color="#EA580C", edgecolor="#9A3412", linewidth=0.5, alpha=0.90,
        label="Verified Case Placement (%, n = 20)"
    )

    # Highlight the winning 07 ACT v2+v3 row with subtle teal tint
    ax.axhspan(y[6] - 0.48, y[6] + 0.48, color="#10A37F", alpha=0.08, zorder=0)

    for idx, (lbl, hk, hn, pk, pn) in enumerate(rows):
        hi_end = h_vals[idx] + h_hi[idx]
        ax.text(hi_end + 1.5, y[idx] - bar_h / 2, f"{hk}/{hn} ({h_vals[idx]:.0f}%)", va="center", fontsize=8, color="#1F2937")
        if pk > 0 or pn == hn:
            ax.text(p_vals[idx] + 1.5, y[idx] + bar_h / 2, f"{pk}/{pn} ({p_vals[idx]:.0f}%)", va="center", fontsize=8, color="#9A3412", fontweight="bold" if pk > 0 else "normal")
        else:
            ax.text(p_vals[idx] + 1.5, y[idx] + bar_h / 2, f"{pk}/{pn} labeled", va="center", fontsize=7.8, color="#6B7280")

    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 76)
    ax.set_xlabel("Success Rate (%)", color="#111827")
    ax.grid(axis="x", linestyle=":", color="#E5E7EB", linewidth=0.9)
    ax.set_axisbelow(True)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.45, 1.02),
        ncol=2,
        frameon=True,
        facecolor="white",
        edgecolor="#E5E7EB",
        framealpha=0.98,
        fontsize=8.3,
    )
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig3_ablation_chart.pdf", bbox_inches="tight")
    fig.savefig(SCRATCH / "fig3_ablation_chart.png", bbox_inches="tight")
    plt.close(fig)


def build_fig4():
    """4-stage closed-loop execution strip from 07_act_v23_clean ep5 (de-glitched)."""
    ds = CACHE / "rollout_ablation20_07_act_v23_clean_20261209_004318"
    metas = pd.concat(
        [pd.read_parquet(f) for f in sorted((ds / "meta/episodes").glob("chunk-*/*.parquet"))],
        ignore_index=True,
    ).set_index("episode_index")
    f_fr = gd.frames(str(ds), metas, 5, "observation.images.front", 30)
    w_fr = gd.frames(str(ds), metas, 5, "observation.images.wrist", 30)
    _, f_bad = gd.scan_episode(f_fr, span=5, thresh=15.0)
    _, w_bad = gd.scan_episode(w_fr, span=5, thresh=15.0)
    f_map = gd.nearest_good(len(f_fr), f_bad)
    w_map = gd.nearest_good(len(w_fr), w_bad)

    stages = [
        (3.0, "1. Approach (t=3.0s)"),
        (6.7, "2. Grasp Bud (t=6.7s)"),
        (10.0, "3. Insert into Case (t=10.0s)"),
        (11.0, "4. Seated + LED On (t=11.0s)"),
    ]
    tw, th = 360, 270
    gap = 8
    font = get_font(17)
    sheet = Image.new("RGB", (4 * tw + 3 * gap, 2 * th + 4), (255, 255, 255))
    for i, (t, title) in enumerate(stages):
        idx = min(len(f_fr) - 1, int(round(t * 30)))
        fi = Image.fromarray(f_fr[int(f_map[idx])]).resize((tw, th), Image.Resampling.LANCZOS)
        wi = Image.fromarray(w_fr[int(w_map[idx])]).resize((tw, th), Image.Resampling.LANCZOS)
        fi = add_banner(fi, title, font)
        gx = i * (tw + gap)
        sheet.paste(fi, (gx, 0))
        sheet.paste(wi, (gx, th + 4))
    draw = ImageDraw.Draw(sheet)
    draw.rectangle([4, 34, 62, 54], fill=(18, 18, 18))
    draw.text((8, 36), "Front", fill=(255, 230, 80), font=get_font(14))
    draw.rectangle([4, th + 10, 62, th + 30], fill=(18, 18, 18))
    draw.text((8, th + 12), "Wrist", fill=(255, 230, 80), font=get_font(14))
    sheet.save(FIG_DIR / "fig4_success_sequence.jpg", quality=92)
    sheet.save(SCRATCH / "fig4_success_sequence.jpg", quality=92)


def build_fig5():
    """fig5a: real vs sim wrist pad comparison; fig5b: Ticket-008 Mac MPS latency chart."""
    shutil.copyfile(REPO / "local/t007/wrist_pad_check.jpg", FIG_DIR / "fig5a_wrist_pad_check.jpg")
    shutil.copyfile(REPO / "local/t007/wrist_pad_check.jpg", SCRATCH / "fig5a_wrist_pad_check.jpg")

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#D1D5DB",
        "axes.linewidth": 0.8,
        "xtick.color": "#374151",
        "ytick.color": "#111827",
    })
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 2.8), dpi=300)

    # Left subplot: Pop-only tick latency (ACT clean_c50 & greenmix_p6_c50, n_act=50 & 10)
    cats = ["clean\n(n=50)", "clean\n(n=10)", "greenmix\n(n=50)", "greenmix\n(n=10)"]
    legacy_pop = [2.80, 2.59, 2.86, 2.60]
    new_pop = [0.59, 0.59, 0.58, 0.59]
    x = np.arange(len(cats))
    bw = 0.35
    ax1.bar(x - bw / 2, legacy_pop, bw, color="#6B7280", edgecolor="#374151", linewidth=0.5, label="Legacy (preprocess/tick)")
    ax1.bar(x + bw / 2, new_pop, bw, color="#10A37F", edgecolor="#065F46", linewidth=0.5, label="Fixed (pop-tick skip)")
    for i in range(len(cats)):
        ax1.text(x[i] - bw / 2, legacy_pop[i] + 0.08, f"{legacy_pop[i]:.2f}", ha="center", fontsize=7.5, color="#374151")
        ax1.text(x[i] + bw / 2, new_pop[i] + 0.08, f"{new_pop[i]:.2f}", ha="center", fontsize=7.5, color="#065F46", fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(cats, fontsize=8)
    ax1.set_ylim(0, 4.25)
    ax1.set_ylabel("Pop-Tick Median (ms)", color="#111827")
    ax1.set_title("(a) ACT Pop-Only Tick Latency", fontsize=9.5, pad=6)
    ax1.grid(axis="y", linestyle=":", color="#E5E7EB", linewidth=0.9)
    ax1.set_axisbelow(True)
    ax1.legend(loc="upper right", fontsize=7.4, frameon=True, facecolor="white", edgecolor="#E5E7EB")

    # Right subplot: Chunk inference latency (ACT vs Diffusion vs 33.3ms budget)
    m_names = ["ACT c50\n(clean)", "ACT c50\n(greenmix)", "Diffusion\n(DDIM 16)"]
    chunk_ms = [42.2, 42.1, 185.8]
    mean_ms = [1.43, 1.42, 9.01]
    x2 = np.arange(len(m_names))
    ax2.bar(x2 - bw / 2, chunk_ms, bw, color="#EA580C", edgecolor="#9A3412", linewidth=0.5, label="Chunk Compute (ms)")
    ax2.bar(x2 + bw / 2, mean_ms, bw, color="#2563EB", edgecolor="#1E40AF", linewidth=0.5, label="Amortized Mean/Tick (ms)")
    ax2.axhline(33.3, color="#B91C1C", linestyle="--", linewidth=1.0, label="30 Hz Budget (33.3 ms)")
    for i in range(len(m_names)):
        ax2.text(x2[i] - bw / 2, chunk_ms[i] + 4, f"{chunk_ms[i]:.1f}", ha="center", fontsize=7.5, color="#9A3412")
        ax2.text(x2[i] + bw / 2, mean_ms[i] + 4, f"{mean_ms[i]:.2f}", ha="center", fontsize=7.5, color="#1E40AF")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(m_names, fontsize=8)
    ax2.set_ylim(0, 228)
    ax2.set_ylabel("Latency (ms)", color="#111827")
    ax2.set_title("(b) Mac MPS Chunk vs. Amortized Cost", fontsize=9.5, pad=6)
    ax2.grid(axis="y", linestyle=":", color="#E5E7EB", linewidth=0.9)
    ax2.set_axisbelow(True)
    ax2.legend(loc="upper left", fontsize=7.3, frameon=True, facecolor="white", edgecolor="#E5E7EB")

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig5b_mps_latency.pdf", bbox_inches="tight")
    fig.savefig(SCRATCH / "fig5b_mps_latency.png", bbox_inches="tight")
    plt.close(fig)


def build_fig_mae_vs_real():
    """GPT-4 Fig 1/3 style: Left = Diffusion offline convergence; Right = Open-loop MAE vs Closed-loop outcomes."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#D1D5DB",
        "axes.linewidth": 0.8,
        "xtick.color": "#374151",
        "ytick.color": "#111827",
    })
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.0), dpi=300)

    # Left panel: Diffusion Policy offline convergence on v3_clean_p6 (2,100 queries/ckpt)
    steps = [10, 20, 30, 40]
    arm_h32 = [4.148, 2.341, 1.481, 0.960]
    grip_h32 = [2.533, 1.536, 0.858, 0.643]
    ax1.plot(steps, arm_h32, marker="o", linewidth=2.0, markersize=5.5, color="#2563EB", label="Arm MAE h32 (deg)")
    ax1.plot(steps, grip_h32, marker="s", linewidth=2.0, markersize=5.0, linestyle="--", color="#10A37F", label="Gripper MAE h32 (0-100)")
    for s, a, g in zip(steps, arm_h32, grip_h32):
        ax1.text(s, a + 0.16, f"{a:.2f}", ha="center", fontsize=7.5, color="#1E40AF")
        ax1.text(s, g - 0.34 if s > 10 else g - 0.35, f"{g:.2f}", ha="center", fontsize=7.5, color="#065F46")
    ax1.annotate(
        "040000 prelim. real:\n0/3 holds (MPS pause)",
        xy=(40, 0.960), xytext=(22.5, 3.15),
        fontsize=7.6, color="#9A3412",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#FFF7ED", edgecolor="#FDBA74", linewidth=0.8),
        arrowprops=dict(arrowstyle="->", color="#EA580C", lw=1.0),
    )
    ax1.set_xticks(steps)
    ax1.set_xticklabels([f"{s}k" for s in steps])
    ax1.set_ylim(0, 4.9)
    ax1.set_xlabel("Training Steps (batch_size=32)", color="#111827")
    ax1.set_ylabel("Offline Train-Ep Error", color="#111827")
    ax1.set_title("(a) Diffusion Offline Convergence", fontsize=9.5, pad=6)
    ax1.grid(True, linestyle=":", color="#E5E7EB", linewidth=0.9)
    ax1.set_axisbelow(True)
    ax1.legend(loc="upper right", fontsize=7.4, frameon=True, facecolor="white", edgecolor="#E5E7EB")

    # Right panel: Open-loop Approach MAE (deg) vs Real Closed-Loop Rates (%)
    models = ["ACT\n(v3 clean)", "ACT\n(v2+v3)", "Pi0.5\n(v3 clean)"]
    mae = [1.84, 2.14, 3.70]
    hold = [4.0, 35.0, 35.0]
    place = [0.0, 20.0, 0.0]

    x = np.arange(len(models))
    bw = 0.25
    b_hold = ax2.bar(x, hold, bw, color="#2563EB", edgecolor="#1E40AF", linewidth=0.5, label="Real Hold >= 2s (%)")
    b_place = ax2.bar(x + bw, place, bw, color="#10A37F", edgecolor="#065F46", linewidth=0.5, label="Real Insertion (%)")
    ax2.set_ylim(0, 48)
    ax2.set_ylabel("Real-Robot Rate (%)", color="#111827")
    ax2.set_xticks(x)
    ax2.set_xticklabels(models, fontsize=8.2)
    ax2.set_title("(b) Offline v3 MAE vs. Real-Robot Outcomes", fontsize=9.5, pad=6)
    ax2.grid(axis="y", linestyle=":", color="#E5E7EB", linewidth=0.9)
    ax2.set_axisbelow(True)

    # Secondary axis for Approach MAE (lower is better offline)
    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.spines["left"].set_visible(False)
    ax2_r.spines["right"].set_color("#D1D5DB")
    b_mae = ax2_r.bar(x - bw, mae, bw, color="#6B7280", edgecolor="#374151", linewidth=0.5, alpha=0.88, label="v3 Appr. MAE (deg)")
    ax2_r.set_ylim(0, 4.8)
    ax2_r.set_ylabel("Open-Loop Approach MAE (deg)", color="#4B5563")
    ax2_r.tick_params(axis="y", colors="#4B5563")

    for i in range(len(models)):
        ax2_r.text(x[i] - bw, mae[i] + 0.11, f"{mae[i]:.2f}°", ha="center", fontsize=7.3, color="#374151")
        ax2.text(x[i], hold[i] + 1.0, f"{hold[i]:.0f}%", ha="center", fontsize=7.3, color="#1E40AF")
        ax2.text(x[i] + bw, place[i] + 1.0, f"{place[i]:.0f}%", ha="center", fontsize=7.3, color="#065F46", fontweight="bold" if place[i] > 0 else "normal")

    handles1, labels1 = ax2.get_legend_handles_labels()
    handles2, labels2 = ax2_r.get_legend_handles_labels()
    ax2.legend(handles2 + handles1, labels2 + labels1, loc="upper left", fontsize=7.0, frameon=True, facecolor="white", edgecolor="#E5E7EB")

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig_mae_vs_real.pdf", bbox_inches="tight")
    fig.savefig(SCRATCH / "fig_mae_vs_real.png", bbox_inches="tight")
    plt.close(fig)


def main():
    build_fig1()
    build_fig2()
    build_fig3()
    build_fig4()
    build_fig5()
    build_fig_mae_vs_real()
    print("ALL FIGURES GENERATED in", FIG_DIR)


if __name__ == "__main__":
    main()
