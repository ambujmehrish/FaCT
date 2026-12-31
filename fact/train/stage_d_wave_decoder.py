"""Stage D (#2): deterministic waveform decoder on FROZEN FaCT tokens.

    torchrun ... -m fact.train.stage_d_wave_decoder \
        --fact-ckpt <runs>/main_c8_rd05/step_0400000.pt \
        --manifest <manifests>/train.tsv --dev-manifest <manifests>/dev.tsv \
        --ckpt-dir <runs>/wavedec_main_c8_rd05

Every competing codec decodes its tokens with a GAN-trained waveform
decoder learned on those tokens; FaCT's path (sampled flow-matching mel +
a separately trained vocoder) is the odd one out. This trains that kind
of decoder for FaCT without touching the tokenizer: the FaCT checkpoint is
frozen (encoder, bottleneck, speaker encoder), so tokens, bitrate and all
factorization results are unchanged.

Input per mel frame: the FaCT decoder condition (content + prosody
[+ residual] embeddings, repeated from 12.5 Hz to the 50 Hz mel rate)
concatenated with the global speaker vector. The residual is removed for
half of the training items when the FaCT run was trained with residual
dropout, so one decoder serves both the full and the tokens-only view.
Architecture, discriminators and losses are the stage-C vocoder's
(Vocos-style generator, MPD + MRD, hinge + feature matching + mel L1).
Not causal: the FaCT encoder may be, but this decoder sees +-few frames.

Segments are 127 x 480 samples (2.54 s): 128 mel frames = 32 tokens, so
the FaCT encoder sees a whole number of tokens and the decoder output is
exactly the segment length.

--utterance-context (required for non-causal encoders): the FaCT condition
is computed on the whole utterance (randomly cropped to at most
--context-seconds) and the generator trains on a random token-aligned
2.54 s window of it, so the decoder sees the features the encoder gives at
evaluation, where it encodes whole utterances. Without it a bidirectional
encoder sees only the 2.54 s clip, whose features differ from the
whole-utterance ones (a causal encoder sees a clip start like an utterance
start, so plain segments are fine there).
"""

from __future__ import annotations

import argparse
import dataclasses
import os
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from ..config import FaCTConfig
from ..realdata import check_training_manifests, refuse_test_flags, require_real_checkpoint
from ..model import FaCT
from ..modules.mel import LogMelSpectrogram
from ..modules.ssl import batch_features_for, features_for, ssl_for_config
from ..vocoder import speaker_loss
from ..vocoder.data import RandomSegments, load_dev_utterances
from ..vocoder.model import (Generator, MelLoss, VocoderConfig, build_discriminators,
                             discriminator_loss, feature_matching_loss, generator_adv_loss,
                             split)
from .stage_c_vocoder import _finite_grads, check_resume, save
from .trainer import cosine_lr, ddp_env, setup_distributed


def load_fact_frozen(path: str, device: str) -> FaCT:
    ck = torch.load(path, map_location="cpu", weights_only=True)
    require_real_checkpoint(ck, path)
    model = FaCT(FaCTConfig.from_dict(ck["config"]))
    model.load_state_dict(ck["model"])
    model = model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def fact_condition(model: FaCT, mel: torch.Tensor, drop_residual: torch.Tensor | None = None,
                   ssl: torch.Tensor | None = None,
                   ref_mel: torch.Tensor | None = None) -> torch.Tensor:
    """mel (B, T, n_mels), T a multiple of frame_stack -> decoder input
    (B, T, cond_dim + spk_dim). drop_residual: (B,) bool, True = tokens only."""
    with torch.no_grad():
        out = model.encode_mel(mel, ssl)
        if drop_residual is not None and out.residual_emb is not None:
            keep = (~drop_residual).to(out.residual_emb.dtype)[:, None, None]
            out = dataclasses.replace(out, residual_emb=out.residual_emb * keep)
        cond = out.decoder_condition()  # (B, T_tok, cond_dim)
        cond = cond.repeat_interleave(model.cfg.encoder.frame_stack, dim=1)[:, : mel.shape[1]]
        spk = model.speaker_encoder(model._norm_mel(ref_mel if ref_mel is not None else mel))
        return torch.cat([cond, spk[:, None].expand(-1, cond.shape[1], -1)], dim=-1)


def utterance_windows(fact: FaCT, mel_fn, items: list, drop, ssl_fn, sample_rate: int,
                      n_frames: int, device, gen: torch.Generator | None = None):
    """Whole-utterance FaCT condition, cut to one random token-aligned window
    per item. items: 1-D waveforms (each >= (n_frames - 1) x hop samples).
    Returns (audio (B, (n_frames - 1) x hop), condition (B, n_frames, D))."""
    s = fact.cfg.encoder.frame_stack
    hop = fact.cfg.audio.hop_length
    seg = (n_frames - 1) * hop
    ys, conds = [], []
    for i, w in enumerate(items):
        w = w.to(device)
        mel = mel_fn(w[None])
        t = mel.shape[1] // s * s
        mel = mel[:, :t]
        ssl = batch_features_for(ssl_fn, w[None], sample_rate, t, device)
        c = fact_condition(fact, mel, None if drop is None else drop[i:i + 1], ssl=ssl)
        last = min(t - n_frames, (w.shape[0] - seg) // hop) // s  # last token-aligned start
        if last < 0:
            raise ValueError(f"item {i}: {w.shape[0]} samples < one {seg}-sample window")
        o = int(torch.randint(0, last + 1, (1,), generator=gen)) * s
        conds.append(c[:, o:o + n_frames])
        ys.append(w[o * hop:o * hop + seg])
    return torch.stack(ys), torch.cat(conds)


def input_dim(model: FaCT) -> int:
    return model.decoder.cond_proj.in_features + model.decoder.spk_proj.in_features


def load_wave_decoder(path: str, device: str = "cpu") -> tuple[Generator, dict]:
    """(generator, checkpoint meta) from a stage-D checkpoint."""
    ck = torch.load(path, map_location="cpu", weights_only=True)
    gen = Generator(VocoderConfig.from_dict(ck["config"]), in_dim=ck["in_dim"])
    gen.load_state_dict(ck["generator"])
    return gen.to(device).eval(), {k: ck[k] for k in ("fact_ckpt", "in_dim", "residual_drop")}


@torch.no_grad()
def validate(gen, fact, mel_fn, dev, device, ssl_fn=None) -> dict:
    from ..eval.reconstruction import mel_distance
    gen.eval()
    s = fact.cfg.encoder.frame_stack
    l1s, pesqs = [], []
    for _, wav in dev:
        y = wav.to(device)[None]
        mel = mel_fn(y)
        mel = mel[:, : mel.shape[1] // s * s]
        ssl = features_for(ssl_fn, wav, gen.cfg.audio.sample_rate, mel.shape[1], device)
        y_hat = gen(fact_condition(fact, mel, ssl=ssl))
        l1s.append(mel_distance(mel.cpu(), mel_fn(y_hat).cpu())[0])
        try:
            from ..eval.metrics_audio import pesq_wb
            pesqs.append(pesq_wb(y[0, : y_hat.shape[1]], y_hat[0], gen.cfg.audio.sample_rate))
        except ImportError:
            pass
    gen.train()
    out = {"val_mel_l1": sum(l1s) / len(l1s)}
    if pesqs:
        out["val_pesq_wb"] = sum(pesqs) / len(pesqs)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fact-ckpt", required=True)
    ap.add_argument("--manifest", required=True,
                    help="training manifest; several comma-separated = their concatenation")
    ap.add_argument("--dev-manifest", required=True)
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--tiny", action="store_true", help="tiny generator/discriminators (tests)")
    ap.add_argument("--set", action="append", default=[], metavar="vocoder.FIELD=VALUE")
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--utterance-context", action="store_true",
                    help="encode whole utterances, train on a window (required for non-causal encoders)")
    ap.add_argument("--context-seconds", type=float, default=20.0)
    ap.add_argument("--spk-loss-coef", type=float, default=0.0,
                    help="weight of the speaker-consistency loss (fact/vocoder/speaker_loss.py); 0 = off")
    ap.add_argument("--spk-loss-model", default="ecapa",
                    help="frozen SV model for that loss; never the evaluation one")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    refuse_test_flags(tiny=args.tiny)
    if args.spk_loss_coef < 0:
        raise SystemExit("--spk-loss-coef must be >= 0")

    is_ddp, rank, world = ddp_env()
    device = setup_distributed("cuda" if args.device.startswith("cuda") else args.device)
    if device.startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    log = print if rank == 0 else (lambda *a, **k: None)

    fact = load_fact_frozen(args.fact_ckpt, device)
    # SSL-input runs (#4): frozen WavLM features of each 24 kHz segment,
    # resampled to 16 kHz and aligned 1:1 with its mel frames.
    ssl_fn = ssl_for_config(fact.cfg, device)
    if (not fact.cfg.encoder.causal or fact.cfg.encoder.ssl_model) and not args.utterance_context:
        raise SystemExit("non-causal FaCT encoder: pass --utterance-context (on 2.54 s clips its "
                         "features differ from the whole-utterance ones used at evaluation)")
    s = fact.cfg.encoder.frame_stack
    if args.tiny:
        from ..vocoder.model import tiny_vocoder_config
        vc = dataclasses.replace(tiny_vocoder_config(), audio=fact.cfg.audio, segment_frames=7)
    else:
        vc = VocoderConfig(audio=fact.cfg.audio, segment_frames=127, batch_size=8,
                           max_steps=250_000)
    for item in args.set:
        key, _, value = item.partition("=")
        section, fld = key.split(".")
        if section != "vocoder":
            raise SystemExit(f"--set {item}: only vocoder.FIELD is configurable")
        old = getattr(vc, fld)
        setattr(vc, fld, value if isinstance(old, str) else type(old)(float(value)))
    if (vc.segment_frames + 1) % s:
        raise SystemExit(f"segment_frames + 1 = {vc.segment_frames + 1} must be a multiple of "
                         f"frame_stack {s} (whole tokens, output = segment length)")
    max_steps = args.steps or vc.max_steps
    # Residual dropout only where tokens remain without it: for the "vae"
    # ablation the continuous latent IS the whole representation.
    p_drop = 0.5 if (fact.bottleneck.residual_up is not None and fact.bottleneck.variant != "vae"
                     and fact.cfg.bottleneck.residual_dropout > 0) else 0.0
    in_dim = input_dim(fact)

    torch.manual_seed(vc.seed)
    gen = Generator(vc, in_dim=in_dim).to(device)
    mpd, mrd = build_discriminators(vc)
    mpd, mrd = mpd.to(device), mrd.to(device)
    mel_fn = LogMelSpectrogram(vc.audio).to(device)
    mel_loss = MelLoss(vc).to(device)
    opt_g = torch.optim.AdamW(gen.parameters(), lr=vc.lr, betas=vc.betas)
    d_params = list(mpd.parameters()) + list(mrd.parameters())
    opt_d = torch.optim.AdamW(d_params, lr=vc.lr, betas=vc.betas)

    run = {"world_size": world, "max_steps": max_steps, "manifest": str(args.manifest),
           "fact_ckpt": str(args.fact_ckpt)}
    if args.utterance_context:  # only when set, so runs without it resume as before
        run["utterance_context_s"] = args.context_seconds
    spk_loss = None
    if args.spk_loss_coef > 0:  # recorded only when on, so older runs resume as before
        run["spk_loss"] = {"coef": args.spk_loss_coef, "model": args.spk_loss_model}
        spk_loss = speaker_loss.SpeakerConsistencyLoss(
            speaker_loss.build_speaker_embedder(args.spk_loss_model, device), vc.audio.sample_rate)
    step = 0
    if args.resume:
        ck = torch.load(args.resume, map_location=device, weights_only=True)
        # Options added after a checkpoint was written take their defaults.
        check_resume(VocoderConfig.from_dict(ck["config"]).to_dict(), vc.to_dict(),
                     ck.get("run", {}), run, args.resume)
        gen.load_state_dict(ck["generator"])
        mpd.load_state_dict(ck["mpd"])
        mrd.load_state_dict(ck["mrd"])
        opt_g.load_state_dict(ck["opt_g"])
        opt_d.load_state_dict(ck["opt_d"])
        step = ck["step"]
        log(f"resumed from {args.resume} at step {step}")
    if args.utterance_context:
        log(f"utterance context: whole utterances up to {args.context_seconds:.0f} s, "
            f"random {vc.segment_samples}-sample windows")

    g_net, mpd_net, mrd_net = gen, mpd, mrd
    if is_ddp:
        from torch.nn.parallel import DistributedDataParallel as DDP
        ids = [int(os.environ.get("LOCAL_RANK", 0))] if device.startswith("cuda") else None
        g_net, mpd_net, mrd_net = DDP(gen, device_ids=ids), DDP(mpd, device_ids=ids), DDP(mrd, device_ids=ids)

    max_seg = int(args.context_seconds * vc.audio.sample_rate) if args.utterance_context else None
    check_training_manifests([args.manifest, args.dev_manifest], vc.audio.sample_rate,
                             args.ckpt_dir, rank, log)
    ds = RandomSegments(args.manifest, vc.audio.sample_rate, vc.segment_samples, vc.seed,
                        rank=rank, step_offset=step, gain_db=vc.gain_db, max_segment=max_seg)
    loader = DataLoader(ds, batch_size=vc.batch_size, num_workers=args.num_workers,
                        pin_memory=device.startswith("cuda"),
                        persistent_workers=args.num_workers > 0,
                        collate_fn=list if args.utterance_context else None)
    dev = load_dev_utterances(args.dev_manifest, vc.val_utts, vc.audio.sample_rate) \
        if rank == 0 else None
    if len(ds.manifests) > 1:
        log("training manifests (share of draws): "
            + ", ".join(f"{m} {f:.1%}" for m, f in ds.shares().items()))
    log(f"stage D: FaCT {args.fact_ckpt} frozen; decoder input {in_dim}-dim, residual "
        f"dropped for {p_drop:.0%} of items; generator "
        f"{sum(p.numel() for p in gen.parameters()) / 1e6:.1f}M; {world} rank(s) x batch "
        f"{vc.batch_size} x {vc.segment_samples} samples"
        + (f"; speaker loss {args.spk_loss_model} x {args.spk_loss_coef}" if spk_loss else ""))

    torch.manual_seed(vc.seed + 1000 * rank + step)
    ckpt_dir = Path(args.ckpt_dir)
    skipped = 0
    t0 = time.time()
    it = iter(loader)
    while step < max_steps:
        lr = cosine_lr(step, vc.warmup_steps, max_steps, vc.lr)
        for opt in (opt_g, opt_d):
            for g in opt.param_groups:
                g["lr"] = lr
        batch = next(it)
        if args.utterance_context:
            b = len(batch)
            drop = (torch.rand(b, device=device) < p_drop) if p_drop > 0 else None
            y, cond = utterance_windows(fact, mel_fn, batch, drop, ssl_fn, vc.audio.sample_rate,
                                        vc.segment_frames + 1, device)
        else:
            y = batch.to(device, non_blocking=True)
            b = y.shape[0]
            mel = mel_fn(y)  # (B, segment_frames + 1, n_mels): a whole number of tokens
            drop = (torch.rand(b, device=device) < p_drop) if p_drop > 0 else None
            ssl = batch_features_for(ssl_fn, y, vc.audio.sample_rate, mel.shape[1], device)
            cond = fact_condition(fact, mel, drop, ssl=ssl)
        y_hat = g_net(cond)[:, : y.shape[1]]

        both = torch.cat([y, y_hat.detach()])
        s_mp, _ = mpd_net(both)
        s_mr, _ = mrd_net(both)
        loss_d = (discriminator_loss(*split(s_mp, b))
                  + vc.mrd_coef * discriminator_loss(*split(s_mr, b)))
        opt_d.zero_grad(set_to_none=True)
        loss_d.backward()
        ok_d = _finite_grads(d_params)
        if ok_d:
            opt_d.step()

        for p in d_params:
            p.requires_grad_(False)
        both = torch.cat([y, y_hat])
        s_mp, f_mp = mpd(both)
        s_mr, f_mr = mrd(both)
        adv = generator_adv_loss(split(s_mp, b)[1]) + vc.mrd_coef * generator_adv_loss(split(s_mr, b)[1])
        fm = feature_matching_loss(f_mp, b) + vc.mrd_coef * feature_matching_loss(f_mr, b)
        mel_l = mel_loss(y, y_hat)
        loss_g = adv + fm + vc.mel_coef * mel_l
        if spk_loss is not None:
            spk_l = spk_loss(y, y_hat)
            loss_g = loss_g + args.spk_loss_coef * spk_l
        opt_g.zero_grad(set_to_none=True)
        loss_g.backward()
        for p in d_params:
            p.requires_grad_(True)
        ok_g = _finite_grads(list(gen.parameters()))
        if ok_g:
            opt_g.step()
        if not (ok_d and ok_g):
            skipped += 1
            log(f"[stage D] step {step + 1}: non-finite gradients, update skipped ({skipped})")
        step += 1

        if step == vc.log_every and device.startswith("cuda"):
            log(f"[stage D] peak GPU memory (rank 0): {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")
        if step % vc.log_every == 0:
            log(f"[stage D] step {step}/{max_steps} lr={lr:.2e} d={loss_d.item():.4f} "
                f"adv={adv.item():.4f} fm={fm.item():.4f} mel={mel_l.item():.4f} "
                + (f"spk={spk_l.item():.4f} " if spk_loss is not None else "")
                + f"({time.time() - t0:.0f}s)")
        if rank == 0 and step % vc.val_every == 0:
            log(f"[stage D] step {step} " + " ".join(
                f"{k}={v:.4f}" for k, v in validate(gen, fact, mel_fn, dev, device, ssl_fn).items()))
        if rank == 0 and step % vc.ckpt_every == 0:
            save(ckpt_dir / f"step_{step:07d}.pt", {
                "generator": gen.state_dict(), "mpd": mpd.state_dict(), "mrd": mrd.state_dict(),
                "opt_g": opt_g.state_dict(), "opt_d": opt_d.state_dict(),
                "step": step, "config": vc.to_dict(), "run": run,
                "fact_ckpt": str(args.fact_ckpt), "in_dim": in_dim, "residual_drop": p_drop,
            }, vc.keep_every)
    if is_ddp:
        import torch.distributed as dist
        dist.barrier()


if __name__ == "__main__":
    main()
