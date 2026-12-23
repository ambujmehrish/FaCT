"""Stage B: shortcut-distill the decoder to 1-2 NFE.

Loads a stage-A checkpoint, freezes encoder + bottleneck + heads (SiTok
recipe), and fine-tunes the decoder with the shortcut self-consistency
objective so 1-2 Euler steps match the many-step flow.

Usage:
    python -m fact.train.stage_b_shortcut --config configs/fact_base.yaml \
        --init runs/stage_a/step_0400000.pt --shards shards/ --ckpt-dir runs/stage_b
"""

from __future__ import annotations

import argparse

import torch

from ..config import FaCTConfig, tiny_config
from ..model import FaCT
from ..realdata import refuse_test_flags, require_real_checkpoint
from .stage_a import build_loader
from .trainer import Trainer, setup_distributed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--init", default=None, help="stage-A checkpoint")
    ap.add_argument("--shards", default=None)
    ap.add_argument("--ckpt-dir", default=None)
    ap.add_argument("--steps", type=int, default=20_000)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--seconds", type=float, default=2.0)
    ap.add_argument("--crop-tokens", type=int, default=None)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--allow-stats-mismatch", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    refuse_test_flags(synthetic=args.synthetic, tiny=args.tiny)

    init_ckpt = torch.load(args.init, map_location="cpu", weights_only=True) if args.init else None
    if init_ckpt is not None:
        require_real_checkpoint(init_ckpt, args.init)
    if init_ckpt is not None and "config" in init_ckpt:
        # Stage B must use the stage-A run's exact config (residual capacity
        # sets the channel noise, residual dropout must stay on, ...), not
        # whatever the yaml says now.
        cfg = FaCTConfig.from_dict(init_ckpt["config"])
        if args.config:
            print(f"note: --config {args.config} ignored; using the config stored in --init")
    else:
        cfg = tiny_config() if args.tiny else (
            FaCTConfig.from_yaml(args.config) if args.config else FaCTConfig()
        )
    if not args.synthetic and not args.shards:
        ap.error("Provide --shards or use --synthetic")
    if args.synthetic:
        print("*** SYNTHETIC SMOKE DATA - pipeline validation only, "
              "NOT a real experiment ***")
    else:
        from ..data.dataset import verify_mel_stats
        verify_mel_stats(args.shards, cfg, allow_mismatch=args.allow_stats_mismatch)

    device = setup_distributed("cuda" if args.device.startswith("cuda") else args.device)
    torch.manual_seed(cfg.train.seed)
    model = FaCT(cfg)
    if init_ckpt is not None:
        model.load_state_dict(init_ckpt["model"])
    trainer = Trainer(model, cfg, stage="b", device=device, ckpt_dir=args.ckpt_dir)
    loader, sampler = build_loader(args, cfg)
    logs = trainer.fit(loader, max_steps=args.steps, sampler=sampler)
    if trainer.rank == 0:
        print(f"Final: {logs}")


if __name__ == "__main__":
    main()
