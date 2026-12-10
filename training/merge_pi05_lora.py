"""Merge a PEFT/LoRA pi0.5 checkpoint into a standalone pretrained_model directory with full model.safetensors.

Fixes the deployment trap where `policy_server` / `policy_server_rtc` calls `PI05Policy.from_pretrained` directly
(which silently returns a randomly initialized model when `model.safetensors` is absent).

Usage:
    uv run python local/merge_pi05_lora.py \
        --adapter outputs/train/pi05_so101_earbuds_v3_greenmix_p6_lora/checkpoints/last/pretrained_model \
        --out     outputs/train/pi05_so101_earbuds_v3_greenmix_p6_lora/checkpoints/last/pretrained_model_merged
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from peft import PeftModel

from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies import get_policy_class


def merge_checkpoint(adapter_dir: Path, out_dir: Path) -> None:
    assert (adapter_dir / "adapter_model.safetensors").exists(), f"Missing adapter_model.safetensors in {adapter_dir}"
    cfg = PreTrainedConfig.from_pretrained(str(adapter_dir))
    base_path = cfg.pretrained_path or "lerobot/pi05_base"
    print(f"Loading base policy from {base_path} ...", flush=True)
    policy_cls = get_policy_class(cfg.type)
    base_policy = policy_cls.from_pretrained(str(base_path), config=cfg)

    print(f"Loading LoRA adapter from {adapter_dir} and merging ...", flush=True)
    peft_model = PeftModel.from_pretrained(base_policy, str(adapter_dir))
    merged = peft_model.merge_and_unload()
    merged.config.use_peft = False

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(out_dir))

    # Copy processor & train config files alongside merged model
    for item in adapter_dir.iterdir():
        if item.name.startswith(("policy_preprocessor", "policy_postprocessor", "train_config")):
            shutil.copy2(item, out_dir / item.name)

    # Force use_peft = false in saved config.json
    cfg_json_path = out_dir / "config.json"
    raw_cfg = json.loads(cfg_json_path.read_text())
    raw_cfg["use_peft"] = False
    cfg_json_path.write_text(json.dumps(raw_cfg, indent=2) + "\n")

    weights = out_dir / "model.safetensors"
    assert weights.exists() and weights.stat().st_size > 1_000_000_000, f"Invalid merged model.safetensors in {out_dir}"
    print(f"SUCCESS: merged full checkpoint ({weights.stat().st_size / 1e9:.2f} GB) -> {out_dir}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--adapter", required=True, help="Path to PEFT pretrained_model dir")
    p.add_argument("--out", required=True, help="Output path for standalone merged pretrained_model dir")
    args = p.parse_args()
    merge_checkpoint(Path(args.adapter), Path(args.out))


if __name__ == "__main__":
    main()
