"""Guards that every experiment runs on real data.

- Test-only modes (--synthetic data, --tiny toy configs) are refused unless
  FACT_TEST_MODE=1 is set (tests/conftest.py does) and the process is not a
  Slurm job: an experiment can never run on them.
- FaCT checkpoints trained on synthetic data or of toy size are refused by
  every consumer (decoders, evals, tokenizers, follow-up training).
- Audio sets (eval sets, training manifests) must look like recorded speech:
  readable, finite, non-silent, with the syllabic energy modulation of speech
  (frame-energy range p95 - p10 >= 8 dB) and a non-flat spectrum on its
  loudest frames (flatness <= 0.4). On 73 LibriSpeech utterances: range
  median 46.7 dB clean, 11.4 dB with white noise at 5 dB SNR (all pass);
  flatness <= 0.11. Refused: white, pink, amplitude-modulated and
  speech-shaped noise, tones, silence, repeated files. At least 90% of a set
  must pass and at most 5% may be exact duplicates.

These checks catch placeholder, generated or missing data. They do not prove
that a carefully constructed artificial signal is speech.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
from pathlib import Path

import numpy as np

TEST_ENV = "FACT_TEST_MODE"
MIN_RANGE_DB = 8.0
MAX_FLATNESS = 0.4
MIN_PEAK = 1e-4
MIN_SECONDS = 0.3
MIN_PASS = 0.9
MAX_DUPLICATES = 0.05
MIN_FACT_PARAMS = 5_000_000


class NotRealData(RuntimeError):
    pass


def test_mode() -> bool:
    return os.environ.get(TEST_ENV) == "1" and "SLURM_JOB_ID" not in os.environ


def refuse_test_flags(**flags: bool) -> None:
    on = [k for k, v in flags.items() if v]
    if on and not test_mode():
        raise SystemExit(f"--{' --'.join(on)} is test-only (synthetic data or a toy config) and is "
                         f"refused for experiments; tests set {TEST_ENV}=1, never inside a Slurm job")


def require_real_checkpoint(ck: dict, path) -> None:
    if test_mode():
        return
    run = ck.get("run") or {}
    if run.get("shards") == "synthetic":
        raise NotRealData(f"{path} was trained on synthetic data (run.shards = 'synthetic')")
    model = ck.get("model")
    if isinstance(model, dict):
        n = sum(v.numel() for v in model.values() if hasattr(v, "numel"))
        if n < MIN_FACT_PARAMS:
            raise NotRealData(f"{path} has {n:,} parameters: a toy (--tiny) model, not an experiment")


def speech_stats(wav, sr: int) -> dict:
    x = np.asarray(wav, dtype=np.float64).reshape(-1)
    out = {"seconds": len(x) / sr, "finite": bool(np.isfinite(x).all())}
    if not out["finite"] or len(x) < int(0.04 * sr):
        return {**out, "peak": 0.0, "range_db": 0.0, "flatness": 1.0}
    n = int(0.02 * sr)
    frames = np.lib.stride_tricks.sliding_window_view(x, n)[:: n // 2]
    db = 20 * np.log10(np.sqrt((frames ** 2).mean(1)) + 1e-10)
    loud = db >= np.percentile(db, 70)
    spec = np.abs(np.fft.rfft(frames[loud] * np.hanning(n), axis=1)) ** 2 + 1e-12
    flat = np.exp(np.log(spec).mean(1)) / spec.mean(1)
    return {**out, "peak": float(np.abs(x).max()),
            "range_db": float(np.percentile(db, 95) - np.percentile(db, 10)),
            "flatness": float(np.median(flat))}


def speech_problem(st: dict) -> str | None:
    if not st["finite"]:
        return "non-finite samples"
    if st["seconds"] < MIN_SECONDS:
        return f"{st['seconds']:.2f} s long"
    if st["peak"] < MIN_PEAK:
        return "silent"
    if st["range_db"] < MIN_RANGE_DB:
        return f"no speech energy modulation ({st['range_db']:.1f} dB)"
    if st["flatness"] > MAX_FLATNESS:
        return f"noise-like spectrum (flatness {st['flatness']:.2f})"
    return None


def check_speech_set(items, source: str) -> dict:
    """items: (key, waveform, sample_rate). Raises NotRealData unless the set
    looks like recorded speech; returns the summary that results record."""
    if not items:
        raise NotRealData(f"{source}: no audio")
    if test_mode():
        return {"source": str(source), "n": len(items), "checked": False}
    bad, hashes = [], set()
    ranges, flats, dups = [], [], 0
    for key, wav, sr in items:
        a = wav.numpy() if hasattr(wav, "numpy") else np.asarray(wav)
        h = hashlib.sha1(np.ascontiguousarray(a, dtype=np.float32).tobytes()).hexdigest()
        dups += h in hashes
        hashes.add(h)
        st = speech_stats(a, sr)
        why = speech_problem(st)
        if why:
            bad.append((key, why))
        else:
            ranges.append(st["range_db"])
            flats.append(st["flatness"])
    n = len(items)
    summary = {"source": str(source), "n": n, "checked": True, "failed": len(bad),
               "duplicates": dups,
               "median_range_db": round(float(np.median(ranges)), 1) if ranges else None,
               "median_flatness": round(float(np.median(flats)), 4) if flats else None,
               "examples": [f"{k}: {w}" for k, w in bad[:5]]}
    if (n - len(bad)) < MIN_PASS * n or dups > MAX_DUPLICATES * n:
        raise NotRealData(f"{source}: does not look like recorded speech: "
                          f"{json.dumps(summary)}")
    return summary


def file_fingerprint(path) -> dict:
    h, size, lines = hashlib.sha256(), 0, 0
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
            size += len(chunk)
            lines += chunk.count(b"\n")
    return {"path": str(path), "sha256": h.hexdigest(), "bytes": size, "lines": lines}


def check_manifests(manifests, sample_rate: int, n: int = 64, seed: int = 0) -> dict:
    """Training manifests (path<TAB>...): fingerprint each, then decode a
    seeded random sample of n entries and require recorded speech."""
    from .data.preprocess import load_audio
    paths = [manifests] if isinstance(manifests, (str, Path)) else list(manifests)
    out = {"manifests": [], "sample": None}
    rng = random.Random(seed)
    for m in paths:
        fp = file_fingerprint(m)
        if fp["lines"] == 0:
            raise NotRealData(f"{m}: empty manifest")
        out["manifests"].append(fp)
        if test_mode():
            continue
        picks, seen = [], 0
        with open(m, encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                seen += 1
                if len(picks) < n:
                    picks.append(line)
                elif (j := rng.randrange(seen)) < n:
                    picks[j] = line
        items, unreadable = [], []
        for line in picks:
            p = line.rstrip("\n").split("\t", 1)[0]
            try:
                items.append((p, load_audio(p, sample_rate), sample_rate))
            except (RuntimeError, OSError) as e:
                unreadable.append(f"{p}: {e}")
        if len(items) < MIN_PASS * len(picks):
            raise NotRealData(f"{m}: {len(unreadable)}/{len(picks)} sampled files unreadable, "
                              f"e.g. {unreadable[:3]}")
        out["sample"] = (out["sample"] or []) + [check_speech_set(items, m)]
    return out


def check_training_manifests(manifest_arg, sample_rate: int, ckpt_dir, rank: int = 0, log=print) -> None:
    """Rank 0: check the comma-separated training (and dev) manifests and
    append the summary to <ckpt_dir>/data_check.jsonl."""
    if rank != 0:
        return
    import time
    paths = [m for arg in (manifest_arg if isinstance(manifest_arg, (list, tuple)) else [manifest_arg])
             for m in str(arg).split(",") if m]
    summary = check_manifests(paths, sample_rate)
    summary["time_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    Path(ckpt_dir).mkdir(parents=True, exist_ok=True)
    with open(Path(ckpt_dir) / "data_check.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps(summary) + "\n")
    for fp in summary["manifests"]:
        log(f"[data] {fp['path']}: {fp['lines']} lines, sha256 {fp['sha256'][:16]}")
    for s in summary["sample"] or []:
        log(f"[data] sample of {s['n']} from {s['source']}: {s['failed']} not speech-like, "
            f"median range {s['median_range_db']} dB, flatness {s['median_flatness']}")
