# Results freeze: 2026-11-10

Work paused until after the CVPR deadline (user decision). The freeze is the
merge of this branch into `main` on 2026-11-10 (PR "Freeze 2026-11-10"). The
tag `fact-freeze-2026-11-10` could not be pushed from the sandbox; create it on
that merge commit with
`git tag -a fact-freeze-2026-11-10 <commit> -m "results freeze" && git push origin fact-freeze-2026-11-10`. After the freeze, a number changes
only through a new, documented run, recorded below under "After the freeze".

## How to read the numbers

- **Rules:**
  - the protocol is docs/EVAL_PROTOCOL.md: dev selects, test reports;
  - claim wording and caveats are in docs/CLAIMS.md;
  - remaining work is in docs/ICML_TODO.md.
- **Statistics:** paired 95% bootstrap CIs on the same utterances; * means
  the CI excludes 0.
- **Provenance:** every result JSON written since 2026-11-03 carries a
  `provenance` block (git commit, host, Slurm job, argv). Job logs are in
  results/logs/.

## Tables (rebuild with `bash scripts/collect_results.sh`)

| Table | Source files |
|---|---|
| results/tables/recon_ls.md (LibriSpeech test-clean, 2,620 utt.) | results/baseline_recon_ls/*.json, results/fact_recon/*_ls_spkother.json |
| results/tables/recon_emilia.md (Emilia test, 3,783 utt.) | results/baseline_recon_emilia/*.json |
| results/tables/recon_dev.md (dev, selection only) | results/baseline_recon_dev/*.json |
| results/tables/tripwires.md | results/tripwires/*.json |
| results/tables/{dev_sweep,wer_sweep}.md (dev, selection only) | results/fact_recon, results/baseline_recon_dev |

## Other result sets

| Result | Files |
|---|---|
| TTS, FaCT vs Mimi-2 LM | results/tts/test_ls_summary.json (speaker bootstrap), results/tts/test_ls_*.json |
| Prosody control in TTS | results/tts/prosody_ls_summary.json |
| Factorization | results/factorization/main_c8_rd05_ls.json |
| Enrolment ablation | results/enrolment_ablation/summary_paired.md, results/enrolment_ablation/{ls,emilia}/ |
| Padding diagnostic | results/padding_diagnostic/*.json |
| Excluded pilot results | results/_pilot/ (README) |

## Headline rows (selected on dev, EVAL_PROTOCOL rule 4)

| Category | Row |
|---|---|
| Causal | factwave_main_c8_rd05_disjref@0250000 (Emilia-trained stage-D decoder) |
| Streaming | factwave_main_c8_rd05_la4@0250000 (about 200 ms algorithmic latency) |
| Non-causal | fact_ssl_nc_c8_rd05_pfix, flow decoder (T=0.3, CFG=2.0), padding-fix retrain |

## Checkpoints

- **2026-11-03 archive:** 33 final checkpoints at
  `/leonardo_work/AIFAC_S07_041/fact/archive/2026-11-03`, with a sha256
  manifest, pip freeze and HF revisions (completed).
- **2026-11-10 archive:** the padding-fix retrains and their stage-D decoders
  go to `/leonardo_work/AIFAC_S07_041/fact/archive/2026-11-10` (job
  `2026-11-10-archive-checkpoints`, queued at the freeze).
- **Rebuttal backup (queued 2026-11-10, job `2026-11-10-backup-scratch`):**
  - copies everything still on SCRATCH that a rebuttal may need into
    `/leonardo_work/AIFAC_S07_041/fact/rebuttal_backup/2026-11-10`;
  - contents: 62 full checkpoints with optimizer state
    (ops/archive/rebuttal_checkpoints.txt), the Emilia dev/test manifests with
    their audio (rewritten manifests in `manifests/`), the dev shards, and the
    model caches if they are on SCRATCH;
  - `backup_manifest.json` lists every copy with sha256, what was already
    safe on WORK, and anything missing;
  - a path maps back by replacing `/leonardo_scratch` with `<backup>/scratch`.
- **Not backed up:** the training shards (`shards/train_v2`, 46,311 h of mels)
  and the TTS token shards are too large. They are rebuilt from Emilia with
  `slurm/preprocess.sbatch` and `slurm/tts_tokenize.sbatch`.
- **SCRATCH:** originals are on
  `/leonardo_scratch/large/userexternal/amehrish/fact/runs`, which is purged
  after about 40 days.

## Open at the freeze

- **Cost-of-causality ablation:** recompute from the `*_pfix` rows
  (table-only).
- **Done the same afternoon:** the ssl_nc_pfix Emilia rows and both archive
  jobs (see "After the freeze").

## Cluster state at the freeze

- **FaCT jobs:** at the freeze, only the 2 ssl_nc_pfix Emilia evals were
  running. By the afternoon of 2026-11-10 the FaCT queue was empty. Everything
  else had finished or was cancelled; the ssl_nc_pfix stage-D decoders were
  cancelled because stage-D underperforms on non-causal encoders.
- **Runner:** tmux session `fact_runner` on login01 (ops/README.md). Leave it
  running until the archive job and the 2 evals have reported, then stop it
  with `tmux kill-session -t fact_runner` if the GPUs or login node are needed.

## After the freeze

(Record any change to a number here: date, what changed, which run.)

- **2026-11-10, afternoon: ssl_nc_pfix Emilia test rows landed.** These are
  the 2 evals that were running at the freeze. Claim 4 Emilia rows filled:
  - full ΔWER vs FocalCodec 25 Hz +0.21 [−0.06, +0.48] (tie);
  - tokens only +1.26*.
  Tables rebuilt.
- **2026-11-10: rebuttal backup done** (job 64051021): 7,069 files,
  181.7 GB, to `/leonardo_work/AIFAC_S07_041/fact/rebuttal_backup/2026-11-10`.
  - The job reads FAILED only because the backup script exits non-zero when
    a listed checkpoint is missing.
  - The 6 missing checkpoints are not needed:
    - `tts_{fact,mimi2}[_b1]`: earlier TTS chains, cancelled on 2026-10-28;
      the reported TTS models are the `_b1r` ones, which were copied;
    - `wavedec_{noncausal,ssl_nc}_c8_rd05_ltts`: excluded segment-trained
      decoders.
  - The model cache was already on WORK.
- **2026-11-10: retrain-checkpoint archive done** (4 checkpoints,
  `archive/2026-11-10`).
- **2026-11-18: clean-subset lists copied to WORK.** The Emilia-EN training
  manifests filtered by DNSMOS (quality-filter run of 2026-10-28) are now in
  `/leonardo_work/AIFAC_S07_041/fact/manifests_backup/quality/`, with sizes
  verified:
  - `train_dnsmos3.4.tsv`: 10,271 h;
  - `train_dnsmos3.5.tsv`: 1,904 h;
  - `train_dnsmos3.6.tsv`: 58.5 h;
  - `report.json`.
  The audio they point to is still on SCRATCH.

- **2026-11-19: phase 0 (enrolment = mean speaker vector of up to 3 other
  utterances, `spk_ref=other3`) landed** (12 evals, current Emilia
  decoders). Rows in `results/enrolment_ablation/{dev,ls,emilia}/`; paired
  vs `spk_ref=other` on the same utterances.
  - Dev (selection, full view): la4 ΔUTMOS +0.027*, ΔSIM +0.004*, ΔWER
    −0.30 (tie); disjref ΔUTMOS +0.005 (tie), ΔSIM +0.004*, ΔWER −0.15
    (tie). Selected on dev: other3 helps or ties everywhere.
  - Test (reporting): ΔUTMOS +0.011 to +0.075*, ΔSIM +0.003 to +0.012*,
    WER ties (one tokens-only Emilia row −0.16*). The gap to FocalCodec
    (UTMOS 4.14 LS) is not closed by this alone.
  - No headline row changed yet; other3 is a protocol change to adopt only
    together with the phase 1 decoders.
- **2026-11-22: paused by Leonardo maintenance (23–26 Nov).** Phase 1
  decoders at about 205K of 250K steps; parts 2–6 and the 12 evals left
  queued. Restart steps: docs/ICML_TODO.md, "Restart point".
- **2026-11-25: phase 1 (same 17.3M decoders retrained on the DNSMOS≥3.5
  Emilia subset, `*_clean35`) landed**, 250K steps, paired vs the old
  decoders on the same utterances, `spk_ref=other`.
  - Dev (selection): UTMOS +0.058 to +0.099* in all 4 rows; SIM −0.002 to
    −0.003*; WER tie except disjref tokens-only +0.50*. Selected on dev:
    clean35 (quality gain ≫ the SIM/WER cost).
  - Test LS: UTMOS +0.10 to +0.19* (la4 full 3.25 → 3.44, disjref full
    3.47 → 3.60), SIM +0.001 to +0.002*, WER tie.
  - Test Emilia: UTMOS +0.06 to +0.09*, SIM −0.002 to −0.005*, WER +0.21
    to +0.35 (significant in 2 of 4 rows).
- **2026-11-25: new baseline rows on test** (same harness): FACodec 4.8
  kbps (LS WER 3.23 / UTMOS 4.11), FACodec without detail codes 2.4 kbps
  (3.04 / 3.62), ZipCodec 0.8 kbps (3.29 / 3.89). Their SIM uses the
  utterance's own timbre, so compare with FaCT `spk_ref=full` (LS la4
  0.947, disjref 0.931), not `spk_ref=other`.
- **2026-11-25: FACodec factorization + VC head-to-head on LS test**
  (`results/facodec/ls.json`) and FaCT la4 VC (`results/vc/la4_ls.json`),
  same 2,620 utterances and the same target choice.
- **2026-11-25: Emilia head-to-head landed** (`results/facodec/emilia.json`,
  `results/vc/la4_emilia.json`, 3,783 utterances, same targets).
  - FACodec prosody codes with all codes: +4 st shift → +0.01 st (no
    control); without detail codes +3.36 st.
  - Cross-group VC, FaCT vs FACodec (all codes): sim to target 0.866 vs
    0.716; sim to source 0.632 vs 0.826 (real different speakers 0.554);
    with the target pitch range (vcpm) sim to target 0.895 vs 0.777, pitch
    gap 1.11 vs 2.09 st, closer to target than to source 0.94 vs 0.55.
    FACodec has the lower WER (6.9 vs 10.8).
  - FaCT has no Emilia factorization run (pitch swap tests are LS only).
- **2026-11-29: run B landed** (`*_c35ltts`: same 17.3M decoders on clean
  Emilia + LibriTTS pooled, 69% / 31% of draws), paired vs `*_clean35`.
  - Dev (selection): UTMOS +0.021 to +0.055* in all 4 rows; WER tie; SIM
    +0.002* (la4) / tie (disjref). Selected on dev: `*_c35ltts`.
  - Test LS: UTMOS +0.12 to +0.19* (la4 full 3.44 → 3.57, disjref full
    3.60 → 3.75), SIM +0.004 to +0.007*, WER tie.
  - Test Emilia: UTMOS +0.015 to +0.062*, WER tie, SIM tie.
  - vs the LibriTTS-only decoders: same LS quality (disjref tie, la4
    −0.06*) without their Emilia loss (Emilia WER −0.40* / −0.61*, SIM
    +0.015* / +0.035*).
- **2026-11-30: phase 2 landed** (`*_clean35_spk` = `*_clean35` + speaker-
  consistency loss, ECAPA, weight 1.0; same data and generator), paired vs
  `*_clean35`.
  - Dev (selection): UTMOS +0.026 to +0.047* in all 4 rows; SIM +0.001 to
    +0.004*; WER tie (la4 −0.4, CI just touches 0).
  - Test LS: UTMOS +0.06 to +0.17* (disjref full 3.60 → 3.74), SIM +0.004
    to +0.008*, WER tie. Test Emilia: UTMOS +0.03 to +0.04*, SIM +0.002 to
    +0.003*, WER tie (la4 tokens-only row rerun: GPU ECC error).
  - The SIM gain is small next to the 0.04–0.05 gap to FACodec/ZipCodec.
  - vs `*_c35ltts` on dev: tie (la4), disjref UTMOS +0.014* SIM +0.002*.
- **2026-12-09: combined causal decoder landed** (`la4_c35ltts_spk` = clean
  Emilia + LibriTTS pooled AND speaker loss; same 17.3M generator, 250K).
  Dev (selection) only, n = 1158, paired; no test evaluation was run.
  - vs `la4_c35ltts` (currently selected): tokens-only WER −0.59*
    [−1.19, −0.08], UTMOS −0.017*, SIM +0.002*, mel-L1 tie; full view WER
    −0.05 (tie), UTMOS −0.012 (tie), SIM tie, mel-L1 +0.002*.
  - vs `la4_clean35_spk`: WER, UTMOS, SIM tie in both views; mel-L1 −0.014*
    / −0.010*.
  - vs `la4_clean35`: UTMOS +0.038* / +0.025*, SIM +0.004* / +0.003*, WER
    tie, mel-L1 −0.014* / −0.013*.
  - Reading: the two changes do not add up. The combined decoder ties the
    two single-change decoders on dev; its only gain over `la4_c35ltts` is a
    small tokens-only WER difference whose CI nearly reaches 0, with a small
    UTMOS loss. The same speaker-loss WER gain on dev (−0.4 for
    `clean35_spk`) was a tie on both test sets. No recipe change is
    selected; decision left to the user.
  - Cost on IscrC_RHYME_0: 187.5K → 250K in 8 h 29 min (271 local h); the two
    dev evals 37 min each (about 10 local h).

- **2026-12-23: wide causal decoder (43.0M, dim 1024 / FFN 2048) vs 17.3M**, both
  `la4_c35ltts` recipe, 12.5 Hz `main_c8_rd05`, 250K. Dev (selection) only,
  n = 1158, paired bootstrap 95% CI, wide minus 17.3M; no test evaluation run.
  - Tokens only: WER -0.54* [-1.22, -0.01], UTMOS +0.063* [+0.051, +0.074],
    SIM +0.003*, mel-L1 -0.006*, PESQ-WB +0.012*, STOI +0.006*, F0 RMSE -0.38 Hz*.
  - Full: WER -0.12 (tie), UTMOS +0.069* [+0.056, +0.082], SIM tie, mel-L1
    -0.006*, PESQ-WB +0.021*, STOI +0.006*, F0 RMSE tie.
  - Reading: consistent but small. Decoder width alone does not close the
    UTMOS gap to FocalCodec-Stream. Selected the wide decoder for the 25 Hz
    FocalCodec-Stream comparison (the 17.3M rule is lifted only there).

- **2026-12-28: price of causality recomputed with the padding-fixed non-causal arm** (table only,
  no new runs; `results/tables/price_of_causality.md`). Full view, non-causal minus causal, flow
  decoder, T=0.3 / CFG=2.0: LibriSpeech ΔWER −7.12 → −7.23 [−8.09, −6.44]*, Emilia −4.93 →
  −4.91 [−5.44, −4.40]*; tokens only −11.81* / −9.45*. The script reproduces the old numbers from
  the bug-trained arm.
- **2026-12-28: consistency scores** (Shu et al. 2020, adapted; `results/tables/consistency_scores.md`,
  from the existing swap tests). c(prosody; pitch) = 1.000 for FaCT and FACodec alike (content
  codes never move pitch). Share of a ±4 st shift reproduced by swapping only the prosody codes:
  FaCT LS 0.947 (tokens only) / 0.939 (full); FACodec 0.773 LS / 0.828 Emilia without detail codes,
  0.002 / 0.003 with all codes. ΔWER of the prosody swap vs recon: FaCT +0.16 / +0.02 (ties);
  FACodec +0.13 to +0.53 (significant in 3 of 4 rows).
- **2026-12-28: FocalCodec-Stream latency on our definition: 80 ms** (code at 912b7f2: block-chunked
  attention, 4 frames of 20 ms, everything else left-padded). Speaker-vector cost: 4,096 bits
  (float16) per vector. Both in `results/tables/latency_bits.md`.

- **2026-12-31: 25 Hz, zero-lookahead wide decoder landed** (`wavedec_main25_c4_rd05_la0_c35ltts_big`,
  43.0M, 250K, on the 25 Hz tokenizer `main25_c4_rd05` @400K; 0.557 kbps tokens, 80 ms). Dev
  (selection) only, n = 1158, paired bootstrap 95% CI; no test evaluation run.
  - Absolute, tokens only / full: WER 24.44 / 17.50, UTMOS 2.12 / 2.58, SIM 0.929 / 0.945,
    mel-L1 1.496 / 1.326, PESQ-WB 1.271 / 1.402, STOI 0.735 / 0.790.
  - Minus the 12.5 Hz wide la4 decoder (`la4_c35ltts_big`, 0.279 kbps, 200 ms): tokens only WER
    +12.91* [+11.96, +13.91], UTMOS -0.956*, SIM -0.012*, PESQ-WB -0.037*, STOI -0.018*, mel-L1
    -0.010*, F0 RMSE -1.0 Hz*; full WER +7.07* [+6.27, +7.85], UTMOS -0.656*, SIM -0.005*,
    PESQ-WB -0.014*, STOI -0.016*, mel-L1 -0.006*.
  - Reading: a clear loss on dev despite twice the token rate; not selected, no test run. Two
    changes are confounded (25 Hz tokenizer, lookahead 4 -> 0 frames). Zero lookahead alone cost
    +4.7 WER / -0.73 UTMOS (tokens only) and +2.9 / -0.37 (full) at 12.5 Hz on Emilia test (old
    17.3M Emilia decoders), so it explains most of the UTMOS loss and part of the WER loss; the
    25 Hz model also has less implicit lookahead (token wait 20 ms vs 60 ms). The tokenizer itself
    has no decoder-free check yet (no tripwire run for `main25_c4_rd05`).
  - Cost on IscrC_RHYME_0: 24 h + 5 h 40 min training, two dev evals of about 40 min.

- **2026-12-31: tripwires on the 25 Hz tokenizer** (`main25_c4_rd05` @400K, dev shards, job 721224;
  `results/tripwires/main25_c4_rd05_0400000.json`), against `main_c8_rd05` @400K: greedy CTC byte
  CER 0.121 vs 0.200; content codebook use 93% vs 72%; flow loss 0.2531 vs 0.2595; tokens-only Δ
  0.0182 vs 0.0257; prosody→pitch 0.745 vs 0.689; content→pitch 0.045 vs 0.039 (majority 0.050 /
  0.052); content→voicing 0.703 vs 0.740 (majority 0.541 / 0.568); no flags. The 25 Hz tokenizer is
  sound, so the dev loss of the zero-lookahead decoder is on the decoder side.
