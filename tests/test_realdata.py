import json
import sys

import numpy as np
import pytest
import soundfile as sf
import torch

from fact import realdata
from fact.realdata import NotRealData

SR = 16_000


@pytest.fixture
def strict(monkeypatch):
    monkeypatch.delenv(realdata.TEST_ENV, raising=False)


def bursts(seed: int, seconds: float = 4.0) -> np.ndarray:
    """Voiced harmonic bursts with pauses: syllable-like energy and spectrum."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * SR)) / SR
    f0 = 110 + 60 * rng.random()
    tone = sum(np.sin(2 * np.pi * k * f0 * t) / k for k in range(1, 12))
    env = (np.sin(2 * np.pi * (3 + rng.random()) * t) > 0.2).astype(float)
    return (0.1 * tone * env + 1e-4 * rng.standard_normal(len(t))).astype(np.float32)


def noise_set(n=20):
    rng = np.random.default_rng(0)
    return [(str(i), 0.1 * rng.standard_normal(3 * SR), SR) for i in range(n)]


def test_speech_like_set_passes(strict):
    s = realdata.check_speech_set([(str(i), bursts(i), SR) for i in range(20)], "bursts")
    assert s["checked"] and s["failed"] == 0 and s["duplicates"] == 0


@pytest.mark.parametrize("items", [
    noise_set(),
    [(str(i), np.zeros(3 * SR), SR) for i in range(20)],
    [(str(i), 0.1 * np.sin(2 * np.pi * (100 + i) * np.arange(3 * SR) / SR), SR) for i in range(20)],
    [(str(i), bursts(0), SR) for i in range(20)],
    [(str(i), np.full(3 * SR, np.nan), SR) for i in range(20)],
    [(str(i), bursts(i)[:1000], SR) for i in range(20)],
])
def test_fake_sets_are_refused(strict, items):
    with pytest.raises(NotRealData):
        realdata.check_speech_set(items, "fake")


def test_more_than_ten_percent_bad_is_refused(strict):
    good = [(str(i), bursts(i), SR) for i in range(17)]
    with pytest.raises(NotRealData):
        realdata.check_speech_set(good + noise_set(3), "mixed")
    realdata.check_speech_set(good + noise_set(1), "mostly real")


def test_test_flags_refused_outside_tests(strict):
    with pytest.raises(SystemExit, match="test-only"):
        realdata.refuse_test_flags(synthetic=True, tiny=False)
    realdata.refuse_test_flags(synthetic=False, tiny=False)


def test_slurm_job_overrides_test_mode(monkeypatch):
    monkeypatch.setenv(realdata.TEST_ENV, "1")
    monkeypatch.setenv("SLURM_JOB_ID", "123")
    with pytest.raises(SystemExit):
        realdata.refuse_test_flags(tiny=True)
    with pytest.raises(NotRealData):
        realdata.check_speech_set(noise_set(), "noise in a job")


def test_synthetic_or_toy_checkpoints_are_refused(strict):
    big = {"w": torch.empty(realdata.MIN_FACT_PARAMS)}
    realdata.require_real_checkpoint({"run": {"shards": "/data/shards"}, "model": big}, "real.pt")
    with pytest.raises(NotRealData, match="synthetic"):
        realdata.require_real_checkpoint({"run": {"shards": "synthetic"}, "model": big}, "s.pt")
    with pytest.raises(NotRealData, match="toy"):
        realdata.require_real_checkpoint({"run": {"shards": "/d"}, "model": {"w": torch.empty(10)}}, "t.pt")


def test_manifest_check_records_and_refuses(strict, tmp_path):
    rows = []
    for i in range(12):
        p = tmp_path / f"{i}.wav"
        sf.write(p, bursts(i), SR)
        rows.append(f"{p}\ttext {i}\n")
    good = tmp_path / "good.tsv"
    good.write_text("".join(rows))
    realdata.check_training_manifests(str(good), SR, tmp_path / "ckpt")
    rec = json.loads((tmp_path / "ckpt" / "data_check.jsonl").read_text().splitlines()[0])
    assert rec["manifests"][0]["lines"] == 12 and rec["sample"][0]["failed"] == 0

    missing = tmp_path / "missing.tsv"
    missing.write_text("".join(f"{tmp_path}/nope{i}.wav\tx\n" for i in range(12)))
    with pytest.raises(NotRealData, match="unreadable"):
        realdata.check_manifests([missing], SR)
    empty = tmp_path / "empty.tsv"
    empty.write_text("")
    with pytest.raises(NotRealData, match="empty"):
        realdata.check_manifests([empty], SR)
    noisy = tmp_path / "noisy.tsv"
    rng = np.random.default_rng(0)
    for i in range(12):
        sf.write(tmp_path / f"n{i}.wav", 0.1 * rng.standard_normal(3 * SR).astype(np.float32), SR)
    noisy.write_text("".join(f"{tmp_path}/n{i}.wav\tx\n" for i in range(12)))
    with pytest.raises(NotRealData):
        realdata.check_training_manifests(f"{good},{noisy}", SR, tmp_path / "ckpt2")


def test_eval_loader_refuses_noise_dir(strict, tmp_path):
    from fact.eval.eval_set import load_eval_wavs
    rng = np.random.default_rng(0)
    for i in range(5):
        sf.write(tmp_path / f"{i}.wav", 0.1 * rng.standard_normal(SR).astype(np.float32), SR)
    with pytest.raises(NotRealData):
        load_eval_wavs(tmp_path, None)


@pytest.mark.parametrize("module,argv", [
    ("fact.train.stage_a", ["--synthetic", "--tiny", "--steps", "1"]),
    ("fact.train.stage_b_shortcut", ["--synthetic", "--tiny", "--steps", "1"]),
    ("fact.train.stage_c_vocoder", ["--tiny", "--manifest", "m", "--dev-manifest", "d", "--ckpt-dir", "c"]),
    ("fact.train.stage_d_wave_decoder", ["--tiny", "--fact-ckpt", "f", "--manifest", "m",
                                         "--dev-manifest", "d", "--ckpt-dir", "c"]),
])
def test_training_entry_points_refuse_test_modes(strict, monkeypatch, module, argv):
    import importlib
    mod = importlib.import_module(module)
    monkeypatch.setattr(sys, "argv", [module, *argv])
    with pytest.raises(SystemExit, match="test-only"):
        mod.main()
