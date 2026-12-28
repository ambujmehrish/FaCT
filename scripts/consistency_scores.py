"""Shu et al. (ICLR 2020) consistency scores from the existing pitch-swap tests.

Generator-based reading of their definitions, with the codec decoder as the generator
and the pitch tracker (relative to the decoder's own reconstruction) as the oracle
measurement of the pitch factor. Groups: I = prosody codes, \\I = content codes.

  c(prosody; pitch) = 1 - E[d_content^2] / s^2
      fix the prosody codes, take the content codes from the pitch-shifted copy:
      the output pitch should not move (their eq. 3). Equivalently, by their
      complement rule, the content codes are restricted away from pitch.
  transfer          = E[d_prosody / s]
      share of the applied pitch change reproduced by swapping the prosody codes alone.
  full swap         = E[d_both / s], the same with both streams swapped (sanity:
      below 1 when a codec keeps pitch in codes outside the two streams).

d_X is the output pitch shift (st) for swap X; s = +4 or -4 st is the shift applied
to the input (pooled). Normalizer: Shu et al. divide by i.i.d. pairs (eq. 12); here
it is the applied intervention, the same for every codec. Restrictiveness of the
prosody codes on the words is reported as the paired corpus-WER change of the
prosody swap vs recon.

    python scripts/consistency_scores.py --out results/tables/consistency_scores.md
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

N_BOOT = 2000
RUNS = [("FaCT main_c8_rd05", "LibriSpeech", "results/factorization/main_c8_rd05_ls.json",
         {"discrete_only": "tokens only", "full": "tokens + residual"}),
        ("FACodec", "LibriSpeech", "results/facodec/ls.json",
         {"discrete_only": "no detail codes", "full": "all codes"}),
        ("FACodec", "Emilia", "results/facodec/emilia.json",
         {"discrete_only": "no detail codes", "full": "all codes"})]


def ci(stat, n, rng):
    b = np.array([stat(rng.integers(0, n, n)) for _ in range(N_BOOT)])
    return np.percentile(b, 2.5), np.percentile(b, 97.5)


def fmt(m, lo, hi, f="{:.3f}", star=False):
    sig = "*" if star and (lo > 0 or hi < 0) else ""
    return f"{f.format(m)} [{f.format(lo)}, {f.format(hi)}]{sig}"


def scores(per: dict, view: str, rng) -> dict:
    dc, dp, db, ss = [], [], [], []
    for m in per.values():
        for s in ("+4", "-4"):
            k = [f"{view}/{c}{s}/shift_st" for c in ("content", "prosody", "both")]
            v = [m.get(x) for x in k]
            if all(x is not None and np.isfinite(x) for x in v):
                dc.append(v[0]); dp.append(v[1]); db.append(v[2]); ss.append(float(s))
    dc, dp, db, ss = map(np.array, (dc, dp, db, ss))
    if len(db) < 10:
        raise SystemExit(f"too few voiced swap pairs in view {view}: {len(db)}")
    cons = lambda i: 1 - np.mean(dc[i] ** 2) / np.mean(ss[i] ** 2)
    trans = lambda i: np.mean(dp[i] / ss[i])
    full = lambda i: np.mean(db[i] / ss[i])
    allx = np.arange(len(db))
    out = {"n_pairs": len(db),
           "consistency": (cons(allx), *ci(cons, len(db), rng)),
           "transfer": (trans(allx), *ci(trans, len(db), rng)),
           "full": (full(allx), *ci(full, len(db), rng))}
    wer = []
    for m in per.values():
        e = [m.get(f"{view}/{c}/wer_errors") for c in ("recon", "prosody+4", "prosody-4")]
        w = m.get(f"{view}/recon/wer_words")
        if None not in e and w:
            wer.append((e[0], (e[1] + e[2]) / 2, w))
    if wer:
        er, ep, w = map(np.array, zip(*wer))
        d = lambda i: 100 * (ep[i].sum() - er[i].sum()) / w[i].sum()
        out["dwer"] = (d(np.arange(len(w))), *ci(d, len(w), rng))
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    rng = np.random.default_rng(0)
    lines = ["# Consistency of the prosody codes for pitch (Shu et al., ICLR 2020, adapted)", "",
             "Test sets, pitch shifts of ±4 st (WORLD), decoded swaps. c = 1 − E[d_content²]/E[d_both²] "
             "(1 = the content codes never move pitch); transfer = share of the applied shift "
             "reproduced by swapping only the prosody codes; full swap = the same with both streams "
             "swapped; ΔWER = prosody swap minus "
             "reconstruction (corpus WER, paired). 95% bootstrap CIs over pairs / utterances, "
             "2,000 resamples; * = ΔWER CI excludes 0. Normalizer is the applied shift s, "
             "not Shu et al.'s i.i.d. pairs. Built by scripts/consistency_scores.py.", "",
             "| codec | test set | view | c(prosody; pitch) | transfer | full swap | ΔWER % (prosody swap) | pairs |",
             "|---|---|---|---|---|---|---|---|"]
    for name, ts, path, views in RUNS:
        p = Path(path)
        if not p.exists():
            raise SystemExit(f"missing result file: {p}")
        per = json.loads(p.read_text(encoding="utf-8"))["per_utterance"]
        for view, vname in views.items():
            s = scores(per, view, rng)
            dw = fmt(*s["dwer"], f="{:+.2f}", star=True) if "dwer" in s else "-"
            lines.append(f"| {name} | {ts} | {vname} | {fmt(*s['consistency'])} | "
                         f"{fmt(*s['transfer'])} | {fmt(*s['full'])} | {dw} | {s['n_pairs']} |")
    args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
