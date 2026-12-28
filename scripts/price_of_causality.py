"""Price-of-causality table: causal main_c8_rd05 vs its non-causal twin, same flow decoder.

Both arms use the same vocoder, sampling setting (T=0.3, CFG=2.0, the main model's
dev-selected one) and enrolment (spk_ref=other); configs/ablation_noncausal.yaml
differs from fact_base only in causality. The non-causal arm is the padding-fixed
retrain (pfix); the bug-trained arm is shown for reference.

    python scripts/price_of_causality.py --out results/tables/price_of_causality.md
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_recon_table import load_baseline, paired, cell  # noqa: E402

SETS = {"LibriSpeech test-clean": "results/baseline_recon_ls",
        "Emilia test": "results/baseline_recon_emilia"}
VIEWS = {"full": "tokens + residual", "discrete_only": "tokens only"}
CAUSAL = "fact_main_c8_rd05_{view}_spkother_werSel"
ARMS = {"non-causal, padding fixed": "fact_noncausal_c8_rd05_pfix_{view}_spkother_T0.3G2.0",
        "non-causal, padding bug (old)": "fact_noncausal_c8_rd05_{view}_spkother_T0.3G2.0"}
COLS = [("wer", "ΔWER %"), ("utmos", "ΔUTMOS"), ("spk_sim", "ΔSIM"),
        ("pesq_wb", "ΔPESQ-WB"), ("stoi", "ΔSTOI")]


def load(d: str, name: str) -> dict:
    p = Path(d) / f"{name}.json"
    if not p.exists():
        raise SystemExit(f"missing result file: {p}")
    return load_baseline(p)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    lines = ["# Price of causality (test sets, flow decoder)", "",
             "Δ = non-causal minus causal, paired per utterance, 95% bootstrap CI "
             "(2,000 resamples; WER is the difference of corpus WERs); * = CI excludes 0. "
             "Both arms: same recipe except causality, same vocoder, T=0.3 / CFG=2.0, "
             "speaker reference = another utterance. Built by scripts/price_of_causality.py.", ""]
    for title, d in SETS.items():
        lines += [f"## {title}", "",
                  "| view | non-causal arm | causal WER % | non-causal WER % | "
                  + " | ".join(h for _, h in COLS) + " | n |",
                  "|" + "---|" * (len(COLS) + 5)]
        for view, vname in VIEWS.items():
            c = load(d, CAUSAL.format(view=view))
            for arm, pat in ARMS.items():
                nc = load(d, pat.format(view=view))
                n = len(set(c["per"]) & set(nc["per"]))
                lines.append(f"| {vname} | {arm} | {cell(c, 'wer', '{:.2f}', None)} | "
                             f"{cell(nc, 'wer', '{:.2f}', None)} | "
                             + " | ".join(paired(nc, c, k) for k, _ in COLS) + f" | {n} |")
        lines.append("")
    args.out.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
