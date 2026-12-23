"""Eval-set loading shared by the baseline and FaCT reconstruction evals."""

from __future__ import annotations

from pathlib import Path

import torch

from ..realdata import check_speech_set

LAST_DATA_CHECK: dict | None = None


def _checked(items, source):
    global LAST_DATA_CHECK
    LAST_DATA_CHECK = check_speech_set(items, source)
    print(f"[data] {source}: {LAST_DATA_CHECK}", flush=True)
    return items


def load_eval_wavs(eval_dir: Path, limit: int | None) -> list[tuple[str, torch.Tensor, int]]:
    import soundfile as sf
    paths = sorted(p for p in eval_dir.rglob("*") if p.suffix.lower() in (".wav", ".flac"))
    if limit:
        paths = paths[:limit]
    if not paths:
        raise FileNotFoundError(f"No .wav/.flac under {eval_dir}")
    out = []
    for p in paths:
        wav, sr = sf.read(p, dtype="float32", always_2d=False)
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        out.append((str(p.relative_to(eval_dir)), torch.from_numpy(wav), sr))
    return _checked(out, eval_dir)


def load_eval_manifest(manifest: Path, limit: int | None,
                       sample_rate: int) -> list[tuple[str, torch.Tensor, int]]:
    """path<TAB>text manifest (e.g. Emilia test.tsv, mp3) -> eval tuples.

    Audio is decoded with the preprocessing loader at `sample_rate` (Emilia
    is natively 24 kHz). The key is the file stem, unique within Emilia.
    """
    from ..data.preprocess import load_audio
    out = []
    with open(manifest, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            path = line.split("\t", 1)[0]
            out.append((Path(path).stem, torch.from_numpy(load_audio(path, sample_rate)),
                        sample_rate))
            if limit and len(out) >= limit:
                break
    if not out:
        raise FileNotFoundError(f"no entries in {manifest}")
    return _checked(out, manifest)


def load_transcripts(eval_dir: Path | None = None,
                     manifest: Path | None = None) -> dict[str, str]:
    """Ground-truth text keyed like the eval tuples: <rel>.txt next to each
    wav (prepare_eval_set.py), or the manifest's text column."""
    texts: dict[str, str] = {}
    if manifest is not None:
        with open(manifest, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    path, _, text = line.rstrip("\n").partition("\t")
                    texts[Path(path).stem] = text
    elif eval_dir is not None:
        for p in sorted(eval_dir.rglob("*.txt")):
            for ext in (".wav", ".flac"):
                if p.with_suffix(ext).exists():
                    texts[str(p.with_suffix(ext).relative_to(eval_dir))] = \
                        p.read_text(encoding="utf-8").strip()
    return texts


def speaker_key(rel: str) -> str:
    """Speaker (or, for Emilia, recording-group) id of an eval utterance key.

    LibriSpeech keys look like '0000_6930-75918-0000.wav' (index_spk-chapter-utt);
    Emilia keys like 'EN_B00082_S04956_W000007' (group = EN_B00082_S04956,
    the finest identity Emilia exposes, see scripts/split_emilia.py).
    """
    import re
    stem = Path(rel).stem
    m = re.fullmatch(r"([A-Z]{2}_B\d+_S\d+)_W\d+", stem)
    if m:
        return m.group(1)
    m = re.fullmatch(r"(?:\d+_)?(\d+)-\d+-\d+", stem)
    if m:
        return m.group(1)
    raise ValueError(f"cannot read a speaker id from eval key {rel!r}")


def reference_partners(keys: list[str], skip_singletons: bool = False) -> dict[str, str]:
    """For each utterance, a DIFFERENT utterance of the same speaker: the next
    one in sorted order (cyclic), so the choice is deterministic. Raises if
    any speaker has a single utterance (no valid enrollment reference),
    unless skip_singletons: those utterances are then left out of the map."""
    if len(set(keys)) != len(keys):
        dup = sorted({k for k in keys if keys.count(k) > 1})[:5]
        raise ValueError(f"duplicate eval keys {dup}: a key could be paired with itself")
    by_spk: dict[str, list[str]] = {}
    for k in sorted(keys):
        by_spk.setdefault(speaker_key(k), []).append(k)
    single = [s for s, ks in by_spk.items() if len(ks) < 2]
    if skip_singletons:
        by_spk = {s: ks for s, ks in by_spk.items() if len(ks) >= 2}
    elif single:
        raise ValueError(f"{len(single)} of {len(by_spk)} speakers have one utterance only; "
                         "'other' needs a second utterance per speaker (use prefix:<s>)")
    partners = {k: ks[(i + 1) % len(ks)] for ks in by_spk.values() for i, k in enumerate(ks)}
    assert all(k != v for k, v in partners.items())  # never the target itself
    return partners


def reference_partner_lists(keys: list[str], n: int, skip_singletons: bool = False) -> dict[str, list[str]]:
    """For each utterance, up to n OTHER utterances of the same speaker: the
    next ones in sorted order (cyclic), so the first is reference_partners'
    choice and the list for n=1 is exactly it. A speaker with m utterances
    gives min(n, m - 1) references each. Singletons as in reference_partners."""
    if n < 1:
        raise ValueError(f"n={n}: need at least one reference")
    first = reference_partners(keys, skip_singletons=skip_singletons)
    by_spk: dict[str, list[str]] = {}
    for k in sorted(first):
        by_spk.setdefault(speaker_key(k), []).append(k)
    out = {k: [ks[(i + j) % len(ks)] for j in range(1, min(n, len(ks) - 1) + 1)]
           for ks in by_spk.values() for i, k in enumerate(ks)}
    assert all(v[0] == first[k] and k not in v for k, v in out.items())
    return out


def cross_speaker_partners(keys: list[str]) -> dict[str, str]:
    """For each utterance, an utterance of a DIFFERENT speaker (enrolment
    ablation): the i-th utterance of the next speaker in sorted order
    (cyclic, i taken modulo that speaker's count). Deterministic."""
    if len(set(keys)) != len(keys):
        dup = sorted({k for k in keys if keys.count(k) > 1})[:5]
        raise ValueError(f"duplicate eval keys {dup}")
    by_spk: dict[str, list[str]] = {}
    for k in sorted(keys):
        by_spk.setdefault(speaker_key(k), []).append(k)
    spks = sorted(by_spk)
    if len(spks) < 2:
        raise ValueError("cross-speaker references need at least two speakers")
    out = {}
    for j, s in enumerate(spks):
        nxt = by_spk[spks[(j + 1) % len(spks)]]
        for i, k in enumerate(by_spk[s]):
            out[k] = nxt[i % len(nxt)]
    assert all(speaker_key(k) != speaker_key(v) for k, v in out.items())
    return out
