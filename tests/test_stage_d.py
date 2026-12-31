"""Stage D (#2): waveform decoder on frozen FaCT tokens."""

import sys

import numpy as np
import pytest
import torch

from fact.config import tiny_config
from fact.model import FaCT


def _corpus(tmp_path, n=4, sr=16_000):
    import soundfile as sf
    rng = np.random.default_rng(0)
    lines = []
    for k in range(n):
        t = np.arange(sr) / sr
        x = 0.3 * np.sin(2 * np.pi * (150 + 30 * k) * t) + 0.01 * rng.standard_normal(sr)
        p = tmp_path / f"u{k}.wav"
        sf.write(p, x.astype("float32"), sr)
        lines.append(f"{p}\ttext\n")
    m = tmp_path / "m.tsv"
    m.write_text("".join(lines))
    return m


def test_stage_d_trains_frozen_fact_and_wraps(tmp_path, monkeypatch):
    from fact.baselines import base as registry
    from fact.train import stage_d_wave_decoder as sd
    cfg = tiny_config()
    cfg.bottleneck.residual_capacity = 2.0
    cfg.bottleneck.residual_dropout = 0.5
    torch.manual_seed(0)
    fact = FaCT(cfg)
    fck = tmp_path / "fact.pt"
    torch.save({"model": fact.state_dict(), "step": 1, "config": cfg.to_dict()}, fck)
    before = {k: v.clone() for k, v in fact.state_dict().items()}
    m = _corpus(tmp_path)
    ck = tmp_path / "ck"
    monkeypatch.setattr(sys, "argv", ["x", "--tiny", "--fact-ckpt", str(fck), "--manifest", str(m),
                                      "--dev-manifest", str(m), "--ckpt-dir", str(ck),
                                      "--device", "cpu", "--steps", "2"])
    sd.main()
    saved = torch.load(ck / "step_0000002.pt", weights_only=True)
    assert saved["residual_drop"] == 0.5 and saved["in_dim"] == sd.input_dim(fact)
    # The FaCT checkpoint itself is untouched (frozen, never saved).
    after = torch.load(fck, weights_only=True)["model"]
    assert all(torch.equal(before[k], after[k]) for k in before)
    wav = 0.1 * torch.randn(1, 16 * 320)
    for view in ("full", "discrete_only"):
        tok = registry.build("fact_wave", device="cpu", decoder=str(ck / "step_0000002.pt"), view=view)
        out = tok.reconstruct(wav)
        assert out.shape == (1, 15 * 320) and torch.isfinite(out).all()
    # Deterministic apart from the capped residual's channel noise.
    torch.manual_seed(3)
    a = registry.build("fact_wave", device="cpu", decoder=str(ck / "step_0000002.pt"),
                       view="discrete_only").reconstruct(wav)
    torch.manual_seed(4)
    b = registry.build("fact_wave", device="cpu", decoder=str(ck / "step_0000002.pt"),
                       view="discrete_only").reconstruct(wav)
    assert torch.allclose(a, b)


def test_fact_vocoded_passes_temperature(tmp_path, monkeypatch):
    import fact.baselines.fact_vocoded as fv
    seen = {}

    class Stub:
        def __init__(self, *a, **k):
            seen.update(k)
    monkeypatch.setattr(fv, "FaCTVocoded", Stub)
    fv._build_fact(device="cpu", ckpt="c", vocoder="v", temperature="0.667", cfg_scale="1.5")
    assert seen["temperature"] == "0.667" and seen["cfg_scale"] == "1.5"


def test_stage_d_ssl_input_model(tmp_path, monkeypatch):
    """SSL-input FaCT runs (#4): stage D feeds aligned WavLM features to the
    frozen encoder in training, validation and the fact_wave wrapper."""
    import fact.modules.ssl as ssl_mod
    from fact.baselines import base as registry
    from fact.train import stage_d_wave_decoder as sd
    from tests.test_ssl_input import _tiny_wavlm
    cfg = tiny_config()
    cfg.encoder.ssl_model, cfg.encoder.ssl_dim = "tiny", 32
    cfg.encoder.causal = False  # WavLM input is bidirectional
    torch.manual_seed(0)
    fck = tmp_path / "fact.pt"
    torch.save({"model": FaCT(cfg).state_dict(), "step": 1, "config": cfg.to_dict()}, fck)
    calls = []

    def fake(c, dev):
        calls.append(c.encoder.ssl_model)
        return ssl_mod.SSLFeatures(layer=2, model=_tiny_wavlm())
    monkeypatch.setattr(sd, "ssl_for_config", fake)
    monkeypatch.setattr(ssl_mod, "ssl_for_config", fake)
    m = _corpus(tmp_path)
    ck = tmp_path / "ck"
    monkeypatch.setattr(sys, "argv", ["x", "--tiny", "--fact-ckpt", str(fck), "--manifest", str(m),
                                      "--dev-manifest", str(m), "--ckpt-dir", str(ck),
                                      "--device", "cpu", "--steps", "2", "--utterance-context",
                                      "--context-seconds", "0.8"])
    sd.main()
    assert calls == ["tiny"]
    tok = registry.build("fact_wave", device="cpu", decoder=str(ck / "step_0000002.pt"))
    wav = 0.1 * torch.randn(1, 16 * 320)
    out = tok.reconstruct(wav)
    assert out.shape == (1, 15 * 320) and torch.isfinite(out).all()
    assert len(tok.tokenize(wav)) == 2


def test_batch_ssl_features_match_single():
    import fact.modules.ssl as ssl_mod
    from tests.test_ssl_input import _tiny_wavlm
    f = ssl_mod.SSLFeatures(layer=2, model=_tiny_wavlm())
    w = 0.1 * torch.randn(2, 127 * 480)
    b = ssl_mod.batch_features_for(f, w, 24_000, 128, "cpu")
    assert b.shape == (2, 128, 32)
    for i in range(2):
        assert torch.allclose(b[i], ssl_mod.features_for(f, w[i], 24_000, 128, "cpu")[0], atol=1e-4)


def test_stage_d_refuses_noncausal_without_utterance_context(tmp_path, monkeypatch):
    """A bidirectional encoder on 2.54 s clips gives features unlike the
    whole-utterance ones used at evaluation: stage D refuses, and with
    --utterance-context it trains (and records it in the run settings)."""
    import pytest

    from fact.train import stage_d_wave_decoder as sd
    cfg = tiny_config()
    cfg.encoder.causal = False
    torch.manual_seed(0)
    fck = tmp_path / "fact.pt"
    torch.save({"model": FaCT(cfg).state_dict(), "step": 1, "config": cfg.to_dict()}, fck)
    m = _corpus(tmp_path)
    base = ["x", "--tiny", "--fact-ckpt", str(fck), "--manifest", str(m), "--dev-manifest", str(m),
            "--device", "cpu", "--steps", "2"]
    monkeypatch.setattr(sys, "argv", base + ["--ckpt-dir", str(tmp_path / "a")])
    with pytest.raises(SystemExit, match="utterance-context"):
        sd.main()
    monkeypatch.setattr(sys, "argv", base + ["--ckpt-dir", str(tmp_path / "b"), "--utterance-context",
                                             "--context-seconds", "0.8"])
    sd.main()
    saved = torch.load(tmp_path / "b" / "step_0000002.pt", weights_only=True)
    assert saved["run"]["utterance_context_s"] == 0.8


def test_utterance_windows_align_audio_and_condition():
    """The window's audio is the exact slice under its condition frames:
    the condition equals the whole-utterance condition at that offset, and
    the window's own mel matches the whole-utterance mel (away from the
    reflection-padded edges)."""
    from fact.modules.mel import LogMelSpectrogram
    from fact.train import stage_d_wave_decoder as sd
    cfg = tiny_config()
    cfg.encoder.causal = False
    torch.manual_seed(0)
    fact = FaCT(cfg).eval()
    mel_fn = LogMelSpectrogram(cfg.audio)
    hop, s, n = cfg.audio.hop_length, cfg.encoder.frame_stack, 4 * cfg.encoder.frame_stack
    w = 0.1 * torch.randn(hop * 60)
    y, cond = sd.utterance_windows(fact, mel_fn, [w], None, None, cfg.audio.sample_rate, n, "cpu",
                                   gen=torch.Generator().manual_seed(3))
    assert y.shape == (1, (n - 1) * hop) and cond.shape[:2] == (1, n)
    starts = [o for o in range(0, w.shape[0] - y.shape[1] + 1, hop * s) if torch.equal(w[o:o + y.shape[1]], y[0])]
    assert len(starts) == 1
    o = starts[0] // hop
    mel = mel_fn(w[None])
    mel = mel[:, : mel.shape[1] // s * s]
    assert torch.allclose(cond, sd.fact_condition(fact, mel)[:, o:o + n], atol=1e-5)
    assert torch.allclose(mel_fn(y)[:, 2:-2], mel[:, o + 2:o + n - 2], atol=1e-4)


def test_fact_wave_uncapped_residual_has_no_bitrate(tmp_path, monkeypatch):
    """An uncapped (KL) residual has no bitrate bound: fact_wave must not
    report the token bitrate alone for the full view."""
    from fact.baselines import base as registry
    from fact.train import stage_d_wave_decoder as sd
    cfg = tiny_config()  # residual_dim 4, residual_capacity 0 -> uncapped
    cfg.bottleneck.residual_dropout = 0.5
    torch.manual_seed(0)
    fck = tmp_path / "fact.pt"
    torch.save({"model": FaCT(cfg).state_dict(), "step": 1, "config": cfg.to_dict()}, fck)
    m = _corpus(tmp_path)
    ck = tmp_path / "ck"
    monkeypatch.setattr(sys, "argv", ["x", "--tiny", "--fact-ckpt", str(fck), "--manifest", str(m),
                                      "--dev-manifest", str(m), "--ckpt-dir", str(ck),
                                      "--device", "cpu", "--steps", "2"])
    sd.main()
    dec = str(ck / "step_0000002.pt")
    assert registry.build("fact_wave", device="cpu", decoder=dec, view="full").discrete_bps is None
    assert registry.build("fact_wave", device="cpu", decoder=dec, view="discrete_only").discrete_bps > 0


def test_stage_d_never_drops_the_vae_latent(tmp_path, monkeypatch):
    from fact.train import stage_d_wave_decoder as sd
    cfg = tiny_config()
    cfg.bottleneck.variant = "vae"
    cfg.bottleneck.vae_dim = 4
    cfg.bottleneck.residual_dropout = 0.5  # inherited from the main run in an ablation
    torch.manual_seed(0)
    fck = tmp_path / "fact.pt"
    torch.save({"model": FaCT(cfg).state_dict(), "step": 1, "config": cfg.to_dict()}, fck)
    m = _corpus(tmp_path)
    ck = tmp_path / "ck"
    monkeypatch.setattr(sys, "argv", ["x", "--tiny", "--fact-ckpt", str(fck), "--manifest", str(m),
                                      "--dev-manifest", str(m), "--ckpt-dir", str(ck),
                                      "--device", "cpu", "--steps", "2"])
    sd.main()
    assert torch.load(ck / "step_0000002.pt", weights_only=True)["residual_drop"] == 0.0


def test_stage_d_on_25hz_tokens_and_two_manifests(tmp_path, monkeypatch):
    """frame_stack 2 (25 Hz tokens) trains and decodes; --manifest a,b = their concatenation."""
    from fact.baselines import base as registry
    from fact.train import stage_d_wave_decoder as sd
    cfg = tiny_config()
    cfg.encoder.frame_stack = 2
    cfg.bottleneck.residual_capacity = 2.0
    cfg.bottleneck.residual_dropout = 0.5
    torch.manual_seed(0)
    fck = tmp_path / "fact.pt"
    torch.save({"model": FaCT(cfg).state_dict(), "step": 1, "config": cfg.to_dict()}, fck)
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    ma, mb = _corpus(tmp_path / "a"), _corpus(tmp_path / "b", n=2)
    ck = tmp_path / "ck"
    monkeypatch.setattr(sys, "argv", ["x", "--tiny", "--fact-ckpt", str(fck), "--manifest", f"{ma},{mb}",
                                      "--dev-manifest", str(ma), "--ckpt-dir", str(ck),
                                      "--device", "cpu", "--steps", "2"])
    sd.main()
    saved = torch.load(ck / "step_0000002.pt", weights_only=True)
    assert saved["run"]["manifest"] == f"{ma},{mb}"
    tok = registry.build("fact_wave", device="cpu", decoder=str(ck / "step_0000002.pt"), view="full")
    full = registry.build("fact_wave", device="cpu", decoder=str(ck / "step_0000002.pt"), view="discrete_only")
    assert tok.frame_rate_hz == 2 * 16_000 / (320 * 4) and full.discrete_bps == 2 * _bps_at_stack4(cfg)
    out = tok.reconstruct(0.1 * torch.randn(1, 16 * 320))
    assert out.shape == (1, 15 * 320) and torch.isfinite(out).all()  # as at frame_stack 4


def test_stage_d_linear_head_trains_resumes_and_decodes(tmp_path, monkeypatch):
    """25 Hz tokens, causal generator, 2 frames of lookahead, WaveNeXt head: the 80 ms configuration."""
    from fact.baselines import base as registry
    from fact.train import stage_d_wave_decoder as sd
    cfg = tiny_config()
    cfg.encoder.frame_stack = 2
    cfg.bottleneck.residual_capacity = 2.0
    cfg.bottleneck.residual_dropout = 0.5
    torch.manual_seed(0)
    fck = tmp_path / "fact.pt"
    torch.save({"model": FaCT(cfg).state_dict(), "step": 1, "config": cfg.to_dict()}, fck)
    m = _corpus(tmp_path)
    ck = tmp_path / "ck"
    argv = ["x", "--tiny", "--fact-ckpt", str(fck), "--manifest", str(m), "--dev-manifest", str(m),
            "--ckpt-dir", str(ck), "--device", "cpu", "--set", "vocoder.causal=1",
            "--set", "vocoder.lookahead=2", "--set", "vocoder.head=linear"]
    monkeypatch.setattr(sys, "argv", argv)
    sd.main()
    (ck / "step_0000004.pt").unlink()
    monkeypatch.setattr(sys, "argv", argv + ["--resume", str(ck / "step_0000002.pt")])
    sd.main()
    saved = torch.load(ck / "step_0000004.pt", weights_only=True)
    assert saved["config"]["head"] == "linear" and saved["config"]["lookahead"] == 2
    dec = registry.build("fact_wave", device="cpu", decoder=str(ck / "step_0000004.pt"), view="discrete_only")
    out = dec.reconstruct(0.1 * torch.randn(1, 16 * 320))
    assert out.shape == (1, 15 * 320) and torch.isfinite(out).all()


def test_stage_d_resumes_checkpoints_written_before_the_head_option(tmp_path, monkeypatch):
    from fact.train import stage_d_wave_decoder as sd
    cfg = tiny_config()
    torch.manual_seed(0)
    fck = tmp_path / "fact.pt"
    torch.save({"model": FaCT(cfg).state_dict(), "step": 1, "config": cfg.to_dict()}, fck)
    m = _corpus(tmp_path)
    ck = tmp_path / "ck"
    argv = ["x", "--tiny", "--fact-ckpt", str(fck), "--manifest", str(m), "--dev-manifest", str(m),
            "--ckpt-dir", str(ck), "--device", "cpu"]
    monkeypatch.setattr(sys, "argv", argv)
    sd.main()
    old = torch.load(ck / "step_0000002.pt", weights_only=True)
    del old["config"]["head"]
    torch.save(old, ck / "step_0000002.pt")
    (ck / "step_0000004.pt").unlink()
    monkeypatch.setattr(sys, "argv", argv + ["--resume", str(ck / "step_0000002.pt")])
    sd.main()
    assert (ck / "step_0000004.pt").exists()
    monkeypatch.setattr(sys, "argv", argv + ["--resume", str(ck / "step_0000002.pt"), "--set", "vocoder.head=linear"])
    with pytest.raises(SystemExit, match="head"):
        sd.main()


def _bps_at_stack4(cfg):
    import copy
    from fact.eval.bitrate import fact_bitrate
    c = copy.deepcopy(cfg)
    c.encoder.frame_stack = 4
    return fact_bitrate(FaCT(c))["discrete_bps"]
