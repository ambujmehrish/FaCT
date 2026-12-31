# ICML: status at the freeze (2026-11-10) and what is left after CVPR

**Decision (user, 2026-11-10):** freeze the work as of today and continue
after the CVPR deadline. GPUs go to CVPR until then. Queue nothing for FaCT
without approval. The freeze record is `results/FROZEN.md`; the claims and
their exact wording are in `docs/CLAIMS.md`.

## Final at the freeze (test sets, paired 95% CIs)

1. **TTS on FaCT tokens vs Mimi-2 tokens:**
   - WER −5.98*, UTMOS +0.96*, SIM +0.088* (CIs resample speakers);
   - the headline result.
2. **Prosody control:** words_moved 0.46 vs 0.82 (Δ −0.35*).
3. **Factorization:**
   - pitch follows the prosody tokens (±3.8 st);
   - content tokens give 0.00 st.
4. **Low bitrate vs Mimi-2 at about 0.28 kbps:** WER −3.3* (LibriSpeech),
   −4.9* (Emilia).
5. **Streaming la4 (200 ms) vs FocalCodec-Stream:** WER ties on LibriSpeech
   and Emilia.
6. **Causal disjref vs FocalCodec 25 Hz:** ties on LibriSpeech; behind on
   Emilia (+1.34*).
7. **Enrolment ablation:**
   - WER does not depend on the enrolment, and the WER ties hold without it;
   - speaker similarity does depend on it.
8. **Padding bug:**
   - fixed, and verified by retraining;
   - WER unchanged for both non-causal arms;
   - causal models unaffected.
9. **Non-causal headline:**
   - ssl_nc_pfix with the flow decoder, selected on dev;
   - ΔWER vs FocalCodec 25 Hz: LibriSpeech −0.40 [−0.87, +0.09], Emilia
     +0.21 [−0.06, +0.48]; both ties;
   - the claim is softened from "lower" to "matches".
10. **Negative result:** stage-D (waveform) decoders underperform on
    non-causal encoders (LibriSpeech WER 18% vs 3.6% with the flow decoder).

## Improvement plan (agreed 2026-11-24): start when GPUs are back

Ranked by reviewer risk. Every GPU item needs the runner restarted after
the maintenance and the user's go-ahead per item (queue nothing silently).

**Priority 1 (reviewers will push hard)**
1. Audio quality (UTMOS 3.25 vs 3.88 streaming, 3.47 vs 4.14 causal):
   a) phase 1 clean-Emilia decoders: trained, evals queued (`2026-11-19-p1r3-*`);
   b) phase 2 speaker-consistency loss (`*_clean35_spk`, code ready);
   c) if a gap remains: longer training or LibriTTS-R added to the clean set.
   Evidence so far: LibriTTS-trained same-size decoders close about 60% of
   the streaming gap (la4 3.25 -> 3.63) but lose on Emilia (WER +0.6-1.0).
2. Only one TTS baseline (Mimi-2, outside its design point): train the same
   300M LM on FocalCodec 25 Hz tokens (about 2 GPU-days).
3. No factorized baseline: FACodec reconstruction + pitch-shift/swap tests
   (wrapper is a stub; about 1 day).
4. Speaker similarity (-0.02 to -0.05 vs FocalCodec): a) same-utterance
   reference (`spk_ref=full`) on test to size the enrolment-protocol part
   (1 GPU-hour); b) adopt `spk_ref=other3` with the phase 1 decoders;
   c) speaker loss (= 1b).

**Priority 2 (weakens claims if missing)**
5. ZipCodec in our harness (direct streaming competitor; wrapper not written).
6. Streaming evidence: WER/UTMOS vs latency for la0 (120 ms) / la4 / la8
   (280 ms), and measured real-time factor on GPU and CPU.
7. Tokens-only intelligibility at strictly matched bits (Emilia +1.2-1.3
   WER vs FocalCodec): frame the bounded residual now; bigger content
   codebook / longer tokenizer training only if time allows.
8. Listening test (MOS, SMOS, prosody preference): IRB + docs/LISTENING_STUDY.md.
9. Voice conversion eval: queued (`2026-11-24-vc-la4-*`).
10. Matched internal ablations never run: `baseline_single_fsq` (factorization
    off, same bits) and `baseline_vae` (discreteness off), plus the
    modelability probe (bits/frame). They are what isolates the method's
    contribution for an ML venue.

**Priority 3 (polish)**: content-token pitch agreement framing (0.39 vs
Mimi 0.64: pitch information removed, not index invariance); price-of-
causality table from `*_pfix`; compare causal with causal; one latency
definition for all systems; enrolment disclosed in every table; English-only
and no speaker-disjoint Emilia split as limitations.

**Operational**: SCRATCH purge early December (archive phase 1 winners to
WORK after checking space, about 88% full); restart `fact_runner` after the
maintenance.

**Prepared 2026-11-24 (code tested; requests in `ops/staged/`, see its README):**
FACodec wrapper (`fact/baselines/facodec.py`, Amphion ns3_codec pinned, real
checkpoint verified: 80 Hz, 6 x 1024 codes = 4.8 kbps, 2.4 kbps without the
detail codes) and FACodec head-to-head eval (`scripts/eval_facodec.py`);
ZipCodec wrapper (`lowrate.py`, verified 6.25 Hz, 0.80 kbps, 160 ms, with its
kNN voice conversion); FocalCodec as a TTS tokenizer (`fact/tts/tokenize.py`,
`fact/tts/codecs.py`); matched ablations via `stage_a --ablation-of`
(bottleneck-only changes enforced); RTF script (`scripts/measure_rtf.py`).
FACodec preview (8 utterances, one real speaker, CPU, not reportable): its
detail codes carry pitch, so +4 st through its prosody codes moves the output
0.00 st with all codes (2.8 st without them) vs FaCT +3.79 / +3.82;
flattened-prosody intonation ratio 0.62-0.88 vs FaCT 0.20-0.21; content-code
agreement under a pitch shift 0.34-0.36 vs FaCT 0.39-0.42.

**Order when GPUs are back**: queued phase 1 + VC evals -> 4a -> 5 and 3
(wrappers can be written before) -> 1b if phase 1 dev shows clean data helps
-> 10 -> 2.

## Fair-comparison plan (2026-11-25): WER and quality at matched bitrate

**Diagnosis (test sets, per-utterance; no bug found).**
- LibriSpeech WER vs FACodec is a tie (+0.50 [−0.40, +1.16]); the real losses
  are Emilia WER (9.2–10.0 vs 6.1) and LibriSpeech UTMOS (3.44–3.60 vs 3.9–4.1).
- Emilia WER loss is spread thinly (FaCT worse on 37% of utterances; 2.5%
  with WER > 50% vs 2.0% for FACodec) and FaCT tracks FocalCodec-Stream in
  every difficulty bucket: the signature of bitrate, not of a failure mode.
- It grows with input noise: gap to copy-synthesis 1.5 points on the
  cleanest third of Emilia, 6.0 on the noisiest (FACodec 0.5 / 1.0).
- Causal encoder: the offline variant at the same bitrate gets 2.98 / 8.08.
- LibriSpeech UTMOS is decoder training data: LibriTTS-trained decoders of
  the same size reach 3.63–3.76 there but hurt Emilia.

**Rule for the paper:** headline comparisons only between systems of the same
bitrate class and the same causal / non-causal class; tables grouped that way.

| FaCT point | kbps | Rate-matched baseline |
|---|---|---|
| 12.5 Hz, tokens only | 0.279 | Mimi-2 (0.275, causal) |
| 12.5 Hz, tokens only | 0.279 | FocalCodec 25 Hz (0.325, non-causal; FaCT uses fewer bits) |
| 25 Hz, tokens only (run A) | 0.557 | FocalCodec-Stream (0.55, causal) |
| 25 Hz, tokens + residual (run A) | 0.557 + ≤0.144 | FocalCodec 50 Hz (0.65, non-causal) |
| 50 Hz (not started) | 1.11 | BigCodec 1.04, Mimi-8 1.1, ZipCodec / xcodec2 0.8; below FACodec's 2.4 minimum |

UTMOS does not follow bitrate for FocalCodec (4.22 at 0.16 kbps), so rate
matching does not close that gap; run B targets it.

**Queued 2026-11-25 (user go-ahead):**
- **A, `main25_c4_rd05`:** main_c8_rd05 with `encoder.frame_stack=2` (25 Hz)
  and `bottleneck.residual_capacity=4` nats/frame (the same ≤0.144 kbps);
  everything else is taken from the reference checkpoint
  (`--ablation-of` with `--allow-change`, which refuses any other change).
  6 chained parts, 2 nodes. Algorithmic latency with 80 ms lookahead:
  160 ms (the token wait drops from 60 to 20 ms).
  **Not queued yet:** its stage-D decoder and evals; the decoder's training
  data is chosen from B's dev result.
- **B, `wavedec_main_c8_rd05_{la4,disjref}_c35ltts`:** the same 17.3M
  decoders on clean Emilia (DNSMOS ≥ 3.5) + LibriTTS, pooled
  (`--manifest a,b` draws as from `cat a b`; the log prints each share).
  6 chained parts each, 1 node; then 4 dev + 8 test evals.
  Decision on dev: against `*_clean35` (UTMOS, WER, SIM).
- Both read SCRATCH (train shards, LibriTTS audio and manifest); a missing
  file stops the job at start.
- **A and C moved to 1 node (2026-11-25, user request):** the 2-node chains
  were cancelled before starting and replaced by `-hz25n1-` (7 parts) and
  `-hz50n1-` (9 parts) on `slurm/stage_a_1node.sbatch`: 4 GPUs × batch 8 ×
  2 accumulated batches = 64 samples per optimizer step, as the 2-node
  reference (`--same-global-batch` checks the product and every other run
  setting). About half the steps per second: the reference ran 2.1 steps/s
  on 2 nodes (400K steps in about 53 h), so expect roughly 5 days at 25 Hz
  and 7 days at 50 Hz.
- **C, `main50_c2_rd05` (queued 2026-11-25, user go-ahead):** as A with
  `encoder.frame_stack=1` (50 Hz, 1.114 kbps) and residual 2 nats/frame
  (again ≤0.144 kbps); 8 chained parts, 2 nodes. Latency with 80 ms
  lookahead: 140 ms. Decoder and evals not queued yet (as for A).
- **Phase 2 (queued 2026-11-25 as `2026-11-25-p2-*`; cluster setup done the same day):**
  `wavedec_main_c8_rd05_{la4,disjref}_clean35_spk` = the `*_clean35`
  recipe + `--spk-loss-coef 1.0 --spk-loss-model ecapa`; 12 training parts
  + 12 evals. Decision on dev against `*_clean35` (SIM, with UTMOS and WER
  not worse).

**Same-data model (queued 2026-11-25, user go-ahead), `mainltts_c8_rd05`:**
the main_c8_rd05 recipe at 12.5 Hz with tokenizer and decoders trained on
LibriTTS train subsets only (585 h, FocalCodec's training data).
- Chain `2026-11-25-ltts-*`: preprocessing to `$FACT_DATA/shards/libritts_train`
  → stage A (1 node, 6 parts) → two decoders on LibriTTS (`wavedec_mainltts_c8_rd05_la4_ltts`
  streaming, `wavedec_mainltts_c8_rd05_ltts` non-causal) → 8 test + 4 dev evals.
- Guarded: `--ablation-of` with `--allow-run-change shards --mel-stats-from-shards`;
  the config differs from the reference only in `audio.mel_mean/mel_std` (the
  corpus statistics) and `train.grad_accum` (1-node layout).
- Fair partner: FocalCodec 25 Hz (LibriTTS, 0.325 kbps, non-causal). Rows to
  compare: Emilia/Emilia, Emilia/LibriTTS (`*_ltts`), LibriTTS/LibriTTS.
- To state in the paper: FocalCodec's encoder starts from WavLM (pretrained on
  far more audio); ours trains from scratch on 585 h (about 24 passes at
  400K steps, so overfitting is possible). LibriSpeech is then in-domain for
  both, Emilia out-of-domain for both.

**Accounts (2026-11-26).** `saldo -b`: `AIFAC_S07_041` ends 2026-12-01 (36.8%
of 2.88M h used; November 26% of the monthly share, so priority is not
penalised by our usage). User: a new account of about 50,000 h is coming, so
do not plan around the end date. When it exists: set it as the queue's
account (`fact/ops/queue.py` `ACCOUNT`, or `"account"` per request) and
resubmit the pending parts; training chains resume from their checkpoints.
Open: whether `/leonardo_work/AIFAC_S07_041` (checkpoints, venv, model cache)
stays readable after the project ends. 26 Nov: all new chains still pending
on Priority (5,515 jobs waiting cluster-wide); LibriTTS preprocessing done
(552 h, 337,989 utterances; mel mean −3.97, std 4.07).

**27 Nov: first starts.** The four decoders (mixed data, speaker loss) started
26 Nov about 20:00 and passed 93–103K of 250K steps in 11.7 h. Part 1 of the
25 Hz and 50 Hz encoders stopped after 1 minute: `--ablation-of` compared the
reference checkpoint's raw config with the current schema, and
`main_c8_rd05` predates six config fields (`distill`, `encoder.chunk_tokens`,
`encoder.ssl_*`, `speaker.ref_mode`), which were reported as changes. Fixed
(compare after loading the reference into the current schema; test added);
chains resubmitted as `2026-11-27-hz25r2-*` / `-hz50r2-*`, old later parts
cancelled. The LibriTTS tokenizer job was still pending and uses the fixed code.

**Combined decoder (queued 2026-11-30, user go-ahead):**
`wavedec_main_c8_rd05_{la4,disjref}_c35ltts_spk` = run B's data (clean Emilia +
LibriTTS) + phase 2's speaker loss; same 17.3M generator. 3 parts per chain
(about 33 h of training; leftover parts cancelled once 250K is reached), then
4 dev + 8 test evals. Decision on dev against `*_c35ltts` and `*_clean35_spk`.
If it wins, it is the decoder recipe for the 25 Hz, 50 Hz and LibriTTS encoders.

## Restart point: Leonardo maintenance 23–26 Nov 2026

Booster is down on 23–24 Nov; part of it stays in maintenance until 26 Nov.
Everything is left queued (user decision, 22 Nov). State on 22 Nov, 21:50 CET:

- **Phase 0 (done, 19 Nov):** `spk_ref=other3` vs `other`, results in
  `results/enrolment_ablation/` and `results/FROZEN.md`. Small significant
  UTMOS/SIM gains, WER ties; adopt together with the phase 1 decoders.
- **Phase 1 training (`2026-11-19-p1r3-train-*`, 1 node, batch 16):**
  - part 1 of both decoders ended at its 24 h limit on 22 Nov 05:51;
    checkpoints at about step 205K of 250K in
    `$FACT_RUNS/wavedec_main_c8_rd05_{disjref,la4}_clean35/`;
  - part 2 (jobs 64867894 disjref, 64867911 la4) pending; it needs about
    5.2 h at 2.39 steps/s. Suggested to the user: lower its limit to 7 h
    (`scontrol update JobId=64867894,64867911 TimeLimit=07:00:00`) so it
    can fit before the maintenance reservation;
  - parts 3–6 pending; they resume from the last checkpoint if part 2 is
    cut short, and exit at once if 250K is reached.
- **Update 23 Nov:** after the 7 h limit change, part 2 of both decoders ran
  on 22–23 Nov and reached step 250000 (finished 04:20 CET); parts 3–6
  cancelled (`ops/cancel/2026-11-23-cancel-p1r3-noop-parts.json`).
  Training is done; only the 12 evals remain, queued for when Booster is back.
- **Phase 1 evals (`2026-11-19-p1r3-{dev,ls,emilia}-*`, 12 jobs):** pending,
  after part 6.
- **On 26 Nov:**
  1. check that the runner (`fact_runner`, login01) is alive and the FaCT
     jobs are still queued (`squeue --me`); restart the runner if the login
     node was rebooted (ops/README.md);
  2. once a decoder logs step 250000, cancel its remaining parts (an
     `ops/cancel` file naming the pending `-pN` requests) so its evals start;
  3. decide on dev (`results/baseline_recon_dev/*_clean35*`), then read
     test; if the clean decoders win, the next step is phase 2
     (`*_clean35_spk`, needs `speechbrain` + `--baselines ecapa` setup) and
     `spk_ref=other3`.
- **Deadline:** the clean audio and all checkpoints are on SCRATCH (purge
  about 40 days after last access; early December for the oldest files).
  Phase 1 needs about 1 more day of GPU time after the maintenance.
- **Not FaCT:** `rrswap`/`fsparity` (held) and `audit_vatex` belong to
  another project.

## Open at the freeze (no GPUs needed unless noted)

- **Price-of-causality ablation (claim 7 in CLAIMS):** recompute with the
  retrained non-causal rows (`*_pfix`) instead of the bug-trained ones. This
  is a table-only change.
- **Archives:** done on 2026-11-10 (results/FROZEN.md, "After the freeze").

## After CVPR (each needs approval; ordered by value for reviewers)

0. **Audio quality (UTMOS/SIM gap to FocalCodec), diagnosed 2026-11-18:**
   - **Cause:** every audio-producing part (flow decoder, stage-C vocoder,
     Emilia stage-D decoders) is trained on noisy in-the-wild Emilia. Our
     vocoder fed ground-truth mel reaches only UTMOS 3.60 on LibriSpeech
     (2.98 Emilia), while FocalCodec scores 4.14.
   - **How FocalCodec, FocalCodec-Stream and ZipCodec differ:** they train
     their decoder on clean LibriTTS train-clean-100 for 3–5M steps; we
     train for 250K. In audio seen we are already ahead (250K steps × global
     batch 64 × 2.54 s ≈ 41M s vs about 21M s for FocalCodec), so steps are
     not the cause.
   - **Queued 2026-11-18:** phase 0 (`spk_ref=other3`: mean speaker vector
     of up to 3 other utterances; dev rows with SIM for selection, test rows
     in `results/enrolment_ablation/`) and phase 1 (`*_clean35` decoders,
     same 17.3M generator and settings, `train_dnsmos3.5.tsv`; audio read
     from SCRATCH, nothing copied). Request ids `2026-11-18-p0-*` and
     `2026-11-18-p1r2-*`. The first phase 1 chain (`-p1-*`, 2 parts) was
     cancelled before starting: its jobs got a 4 h time limit from the
     cluster (the sbatch asks for 24 h). `-p1r2-` runs 6 resumable parts
     with checkpoints every 2,500 steps (resume-safe setting), so it
     reaches 250K under either limit; extra parts exit at once.
     On 2026-11-19 the 2-node `-p1r2-` chain had waited 26 h for nodes and
     was replaced by `2026-11-19-p1r3-*`: 1 node × 4 GPUs
     (`slurm/stage_d_wave_decoder_1node.sbatch`) with per-GPU batch 16, so
     the global batch stays 64 and all other settings match the old
     decoders; about 33 h of training.
   - **Phase 2 code ready, not queued:** `--spk-loss-coef` /
     `--spk-loss-model` in `fact/train/stage_d_wave_decoder.py` (pass via
     `EXTRA`); loss in `fact/vocoder/speaker_loss.py`. Default model ECAPA-TDNN
     (`speechbrain/spkrec-ecapa-voxceleb`), a different architecture from the
     evaluation SV model (WavLM-base-plus-sv, which the code refuses).
     Verified in the sandbox: embeddings equal speechbrain's `encode_batch`
     and gradients reach the decoder output. Same generator size.
     - **One-time setup on a login node** (pins torch so pip cannot move it):
       ```bash
       source /leonardo_work/AIFAC_S07_041/fact/fact_env.sh && cd /leonardo_work/AIFAC_S07_041/FaCT
       pip freeze | grep -iE '^(torch|torchaudio|numpy|scipy|huggingface[-_]hub|transformers)==' > $FACT_BASE/sb_constraints.txt
       pip install "speechbrain==1.0.3" -c $FACT_BASE/sb_constraints.txt
       python scripts/download_checkpoints.py --baselines ecapa      # about 80 MB into $FACT_CACHE/hf
       ```
     - **Plan:** after the phase 1 dev rows, one run per decoder on the same
       clean data with `--spk-loss-coef 1.0` (run names `*_clean35_spk`),
       compared with `*_clean35` on dev.
   - **Plan:** keep the tokenizer on all of Emilia. Retrain only the decoders
     (la4 and disjref stage-D, optionally the stage-C vocoder) on clean
     Emilia, using `manifests_backup/quality/train_dnsmos3.5.tsv` (1.9k h)
     or `train_dnsmos3.4.tsv` (10k h), optionally plus LibriTTS-R.
     - **Decoder size is fixed (user decision, 2026-11-18):** the same
       generator as now, dim 512 / intermediate 1536 / 8 layers, 17.3M
       parameters, the structure of FocalCodec's decoder. Only the training
       data changes, so any gain is attributable to the data.
     - same 250K steps and schedule as the current decoders;
     - add a speaker-consistency loss using a speaker-verification model
       other than the evaluation one (a training-loss change, same size);
     - report decoder parameter counts in the paper. For reference, at our
       input width: FocalCodec-Stream-sized decoder (1024/2048/8) 43.0M,
       ZipCodec-sized (1024/4096/20) 177.4M; the FaCT tokenizer is 118.7M.
   - **Cheap first step:** average the enrolment speaker vector over 3
     utterances (evaluation only).
   - **Watch:** Emilia SIM may drop with a cleaner decoder (as with the
     LibriTTS decoders).

0b. **Voice conversion / live speaker change (queued 2026-11-24, no training):**
   `scripts/eval_vc.py` (`fact/eval/vc.py`), streaming la4 decoder, LibriSpeech
   and Emilia test, 4 shards each (`2026-11-24-vc-la4-*`, results in
   `results/vc/`; merge with `python -m fact.eval.factorization merge`).
   - Each source is converted to a same-pitch-group and a cross-group target
     (speaker median F0 < 160 Hz = "low": a proxy for male/female, the sets
     have no gender labels).
   - Conditions: recon; vc (swap the speaker vector only); vcpm (also take
     the prosody tokens from a WORLD pitch-shifted copy of the source, by the
     speakers' median-F0 ratio). The speaker vector carries no pitch, so
     plain vc cannot do cross-gender; vcpm tests whether the prosody stream
     can, without retraining.
   - Metrics: WER, UTMOS, similarity to a held-out target utterance and to
     the source, target-wins rate, pitch gap to the target, intonation
     correlation with the source, real-time factor; full and tokens-only.
   - Earlier evidence (factorization run, non-streaming decoder, LS): vc
     sim to target 0.90 (measured on the reference clip itself, so
     optimistic) vs 0.72 to the source; output pitch moves 0.07 st.

1. **FACodec baseline** (NaturalSpeech 3; the closest factorized codec):
   - reconstruction plus the factorization (pitch-shift / swap) test;
   - the wrapper in `fact/baselines/` is a stub and needs implementing;
   - evals only, about a day.
2. **ZipCodec baseline** (arXiv 2609.11642, Sep 2026, by the FocalCodec
   authors; code, checkpoints and demo at lucadellalib.github.io/zipcodec-web):
   - **Direct competitor for the streaming claim.** It is a streaming codec at
     6.25 Hz and 0.80 kbps (64 dims × 4 levels via scalar spherical
     quantization, so a single stream, not content/prosody factorized), with
     160 ms theoretical latency. It distils WavLM layer 6 into a causal
     842M-parameter transformer, trained on 94k h, at 16 kHz. It runs in real
     time on a CPU.
   - **Published LibriSpeech test-clean numbers:**
     - ZipCodec: UTMOS 3.89, dWER 2.83, Sim 98.0;
     - FocalCodec-Stream@50 (0.80 kbps): 3.85 / 3.68 / 97.0;
     - Mimi (0.83 kbps): 3.44 / 4.77 / 96.6.
   - **Comparability:** dWER (Whisper-small, vs the original audio's
     transcript) is not comparable with our WER (Whisper large-v3 vs the
     ground truth). UTMOS is comparable: their FocalCodec-Stream UTMOS ≈ ours
     for the 0.55 kbps variant (3.88).
   - **Risk for claim 5:** ZipCodec improves on FocalCodec-Stream, which
     already beats FaCT la4 on UTMOS (3.25 Emilia decoder, about 3.6
     LibriTTS decoder, vs about 3.9). Expect ZipCodec to beat la4 on quality
     and probably on WER at 2.9× our token bitrate.
   - **Our differentiators:**
     - 0.28 kbps tokens (≤0.42 with the residual) vs 0.80;
     - factorized content/prosody tokens, with prosody control and the TTS
       results;
     - 200 ms vs 160 ms latency is a slight disadvantage;
     - 12.5 Hz vs 6.25 Hz means more LM steps for us.
   - **Plan:**
     - wrap the released checkpoint in `fact/baselines/`;
     - run LibriSpeech and Emilia reconstruction (paired vs la4, same
       Whisper WER/SIM/UTMOS);
     - also run the factorization test (pitch shift / swap) to show what its
       single stream cannot separate;
     - one GPU, a few hours.
   - **Wording:** state the streaming claim as "the lowest-bitrate streaming
     codec with factorized tokens", not "the best streaming codec".
3. **FocalCodec-token TTS model:**
   - tokenize Emilia with FocalCodec and train the same 300M LM, so the TTS
     comparison includes the strongest codec, not only Mimi-2;
   - about 2 days.
4. **Human listening study:**
   - three tests (docs/LISTENING_STUDY.md, draft);
   - needs IRB approval, the shareable Gradio app, and stimuli from the
     frozen models.
5. **Streaming demo:** a static page plus a screen recording, with la4 and the
   prosody slider (docs/DEMO_PLAN.md).
6. **U-Codec reference row** (arXiv 2510.16718; weights: hf.co/shaunxsyang/U-Codec):
   - **Not a direct competitor.** It solves a different problem: a 5 Hz,
     non-causal, non-factorized codec aimed at fewer LM steps (0.5–1.3 kbps,
     16 kHz). It has no streaming and no content/prosody split. Use it as a
     low-frame-rate reference row and in related work, not as a headline
     comparison.
   - **Plan:** wrap it in `fact/baselines/` and run the LibriSpeech and Emilia
     reconstruction evals in our harness (same Whisper WER and SIM as every
     other row). One GPU, a few hours.
   - **From its paper** (LibriSpeech test-clean; PESQ/STOI/UTMOS are
     comparable, since their Mimi-8 and BigCodec rows match ours; WER/SIM are
     not, since they use a HuBERT ASR and a WavLM-large SV):
     - 5 Hz, 16/32 codebooks: 0.96/1.28 kbps, UTMOS 3.51/3.48, PESQ-WB
       2.41/2.59, STOI 0.92/0.93;
     - FaCT ssl_nc tokens only: 0.28 kbps, UTMOS 3.80, PESQ-WB 1.24,
       STOI 0.72.
7. **Optional:**
   - quantize the enrolment vector (4/8 bits) and report its cost;
   - a larger generator: only as a separately labelled scaling ablation,
     never in the main comparison rows (decoder size is fixed);
   - a speaker-disjoint Emilia split.

## Writing

- main results table with CIs (results/tables/recon_{ls,emilia}.md and the
  paired sections);
- bitrate accounting (tokens + residual bound);
- latency table (fact/eval/latency.py);
- ablation table;
- related work: low-frame-rate codecs for LM-based TTS.
  - Offline: U-Codec (5 Hz), DualCodec, TaDiCodec, FlexiCodec.
  - Streaming: Mimi (12.5 Hz, 0.83–1.1 kbps), FocalCodec-Stream (50 Hz,
    0.55–0.80 kbps), ZipCodec (6.25 Hz, 0.80 kbps, 160 ms).
  - None factorizes content and prosody. FaCT targets streaming (200 ms),
    factorized and controllable tokens at 0.28 kbps;
- limitations, per CLAIMS section 9.

## Information-theoretic framing (30 Nov)

User decision: no new theory; fit FaCT into existing citable theory with analysis and measurements. Draft, existing numbers and gaps: `docs/THEORY_FRAMING.md`. Open, not queued: probe cross-entropies in bits on test sets (incl. prosody->text, ->speaker), a stronger probe family, the same for FACodec.

## 1 Dec housekeeping

- 07:35 status: LibriTTS tokenizer 261K, 25 Hz 192.9K, 50 Hz 153.65K (part 2 of each ended at its 24 h limit; part 3 pending on priority, each still needs a full day). Combined decoders started 30 Nov 21:15, both at 80.4K (7,800 steps/h). No FaCT job failed. Eval 4 h limit applied to 24 jobs (30 Nov 16:15).
- `ops/hold/2026-12-01-timelimit-combo-p2-14h`: part 2 of both combined decoders 24 h -> 14 h (about 8 h of work left after part 1).
- `AIFAC_S07_041` end date is today; jobs were still running and pending on Priority (not on an account limit) at 07:35. Account move waits for the user to name the account.

## 2 Dec housekeeping

- 07:27 status: nothing running, 62 pending. Combined decoders: part 1 of both ended at its 24 h limit at 188.4K of 250K (1 Dec 21:19); part 2 (14 h limit, about 8 h of work) pending on priority. Tokenizers unchanged (LibriTTS 261K, 25 Hz 192.9K, 50 Hz 153.65K); part 3 of each pending on priority, each still needs a full day; Slurm gives the LibriTTS part an estimated start of 2 Dec 11:05, so `AIFAC_S07_041` is still being scheduled the day after its end date. No FaCT job failed. No files changed.

## State at account expiry (2 Dec 2026)

`AIFAC_S07_041` has expired: part 3 of the LibriTTS tokenizer started on 2 Dec
08:03 and was killed after 6 s with no output. On the user's instruction all 55
pending FaCT jobs were cancelled (`ops/cancel/2026-12-02-cancel-all-aifac-expired`).
Nothing has been resubmitted. The remaining work is to be run sparingly on
`IscrC_RHYME_0` and `IscrC_HYMISS`; each submission needs the user's approval,
and `ACCOUNT` / `ACCOUNT_SCRIPTS` in `fact/ops/queue.py` must be widened first.

Where each run stopped (last logged step; the latest checkpoint is expected at
the multiple of the save interval below it, not checked on disk):

| Run | Target | Last step | Expected checkpoint | Left on one node | Billing h (32/h) |
|---|---|---|---|---|---|
| `wavedec_main_c8_rd05_la4_c35ltts_spk` (combined decoder, causal) | 250K | 188.4K | 187.5K | 8 h | 260 |
| `wavedec_main_c8_rd05_disjref_c35ltts_spk` (combined decoder, non-causal) | 250K | 188.4K | 187.5K | 8 h | 260 |
| `mainltts_c8_rd05` (LibriTTS tokenizer, 12.5 Hz) | 400K | 261.0K | 260K | 26 h | 820 |
| `main25_c4_rd05` (25 Hz tokenizer) | 400K | 192.9K | 190K | 52 h | 1,650 |
| `main50_c2_rd05` (50 Hz tokenizer) | 400K | 153.65K | 150K | 77 h | 2,450 |
| `wavedec_mainltts_c8_rd05_la4_ltts`, `wavedec_mainltts_c8_rd05_ltts` | 250K each | not started | none | 29 h each | 1,880 for both |

Evaluations cancelled before they ran (24, about 2 h on one GPU each, 8 billing
h per hour): 12 for the combined decoders and 12 for the LibriTTS model (dev,
Emilia test, LibriSpeech test; tokens-only and full; causal and non-causal).
About 380 billing h in total.

Total to finish what was queued: about 7,700 billing h. Never queued: stage-D
decoders and evals for the 25 Hz and 50 Hz tokenizers; staged groups E and F.

Suggested order, cheapest decision first:
1. Combined decoders to 250K and their 12 evals (about 710 h): fixes the decoder recipe.
2. LibriTTS tokenizer, its two decoders and 12 evals (about 2,900 h): the same-data comparison with FACodec.
3. 25 Hz tokenizer (1,650 h plus decoders): the matched-bitrate comparison at 0.56 kbps.
4. 50 Hz tokenizer (2,450 h plus decoders): the most expensive and the least needed.

Storage to check: the cluster clone of this repo, the Python environment,
`fact_env.sh`, the eval sets and the kept checkpoints are under
`/leonardo_work/AIFAC_S07_041/`. Run checkpoints are under
`/leonardo_scratch/large/userexternal/amehrish/fact/runs`. Whether and for how
long the expired project's work area stays readable has not been checked.

**Standing instruction (user, 2 Dec):** no mass job submission until the next project is approved (expected in a few days). Nothing is queued in the meantime; any single job needs explicit approval.

## 2 Dec: first job on RHYME

- All 55 cancellations were applied at 16:21 (no errors, none skipped).
- User approved one job on `IscrC_RHYME_0`, to run alone and finish: `2026-12-02-rhyme-train-wavedec_main_c8_rd05_la4_c35ltts_spk-p4` (causal combined decoder, 187.5K -> 250K, 13 h limit). Estimate to check against the real bill: about 8 h, about 260 local h. `ACCOUNT_SCRIPTS` now lets the one-node decoder script use RHYME; every further job still needs approval.

## 3 Dec: RHYME decoder job split into three segments (user, by hand)

- Measured speed for this decoder: 0.461 s/step on one node (job 65239595: 67,500 steps in 31,114 s; job 65594177: 0.459 s/step). Remaining 62,500 steps = about 8 h 05 min, about 258 local h.
- Job 65937720 waited a day (reason PartitionConfig; long limits wait, 1-4 h limits start). The user lowered it to 04:00:00 and submitted two chained segments by hand from the cluster clone, same environment variables as the request: 66086582 (4 h, afterany 65937720) and 66086583 (3 h, afterany 66086582). These two are not queue requests; they appear only in the cluster section of the status file and in results/logs.
- Expected: about 217.5K after segment 1, 247.5K after segment 2, 250K about 25 min into segment 3; about 273 local h in total.
- Resume checked in code: `--resume` takes a path; checkpoints every 2,500 steps with an atomic save; weights, discriminators, optimizers and step are restored; the data stream and seed restart from the resume step, so a resumed run is the same procedure but not bit-identical to an uninterrupted one. Chains must use afterany (a segment that hits its limit ends as TIMEOUT).

## 7 Dec: hand-submitted decoder segments failed at start

- Segment 1 (65937720, runner-submitted) ended at its limit on 4 Dec: checkpoint 217.5K, 0.461 s/step, about 130 local h.
- Segments 2 and 3 (66086582, 66086583, submitted by hand) started on 6 Dec about 18:52 after about 58 h pending and exited in 4 s: `/leonardo_work/IscrC_RHYME_0/fact/fact_env.sh: No such file or directory`. The job script sources `${FACT_ENV:-$WORK/fact/fact_env.sh}`; in the login shell `$WORK` now points to the RHYME project, in the runner it still points to the AIFAC area. The hand commands did not set `FACT_ENV`. Nothing was trained and nothing was lost; cost is a few seconds.
- Remaining: 32,500 steps (217.5K -> 250K), about 4 h 15 min, about 135 local h. Not resubmitted; waiting for the user. Any hand submission must export `FACT_ENV=/leonardo_work/AIFAC_S07_041/fact/fact_env.sh`; requests through the runner do not need it.
- 7 Dec, after telling the user: the remaining 32,500 steps were resubmitted through the queue on RHYME as two chained requests, `...la4_c35ltts_spk-p5` (4 h) and `-p6` (2 h, afterany). Both set `FACT_ENV=${FACT_BASE}/fact_env.sh`, so they no longer depend on `$WORK`.

## 8 Dec: causal combined decoder finished (250K)

- `wavedec_main_c8_rd05_la4_c35ltts_spk` reached 250K on 8 Dec 03:16 (job 66569025 COMPLETED; final validation mel L1 1.1367, PESQ-WB 1.4538, training-time check only).
- RHYME run time for 187.5K -> 250K: 4:03:25 + 4:03:18 + 0:22:11 = 8 h 29 min = 271 local h at 32/h, against the estimate of about 8.5 h / 273. Speed 0.461-0.462 s/step throughout. `saldo -b` at 8 Dec 07:12 still showed 129 h for December (accounting had not yet added the 7-8 Dec jobs).
- Not queued, waiting for the user: dev evaluations of this decoder (then test for the winner), the non-causal twin (still at 187.5K), everything else in the 2 Dec list.
- 8 Dec: user approved the dev evaluations of the causal combined decoder. Queued on RHYME: `2026-12-08-rhyme-dev-la4_c35ltts_spk-discrete_only` and `-full` (1 GPU each, 2 h limit; the same evals took about 40 min on 29 Nov, about 5 local h each). `eval_baselines.sbatch` may now name RHYME; each job still needs approval.

## 10 Dec: codec-paper fix plan (staged, not queued)

User: "We need codec paper lets fix it first". Target: beat FocalCodec-Stream at its own operating point (0.55 kbps, 80 ms, causal). Staged in `ops/staged/` (2026-12-10-rhyme-*), waiting for approval and for the runner to be restarted:
- 25 Hz tokenizer `main25_c4_rd05` to 400K (3 chained parts, about 52 h, about 1,650 local h).
- Wider causal decoder test on the 12.5 Hz model (`la4_c35ltts_big`: dim 1024, FFN 2048, 43.0M vs 17.3M, the width FocalCodec-Stream reports), 250K steps, then 2 dev evals; speed not measured (estimate 1,500-1,900 local h). Needs the user to lift the 17.3M decoder rule.
- Then: 25 Hz decoder with no lookahead (80 ms by our formula) using the winning recipe; three-utterance enrolment; FocalCodec-Stream latency on our definition; tokens-only headline, speaker vector bits counted.
Pushing needs `stage_a_1node.sbatch` added to IscrC_RHYME_0 in `ACCOUNT_SCRIPTS`.
- 10 Dec: user approved both and lifted the 17.3M decoder rule for this comparison ("yes approved, queue both on RHYME"). Queued: `2026-12-10-rhyme-train-main25_c4_rd05-p1..p3`, `...-wavedec_main_c8_rd05_la4_c35ltts_big-p1..p3` and the two dev evals. `stage_a_1node.sbatch` may now name RHYME. The runner had been silent since 9 Dec 18:37; jobs are submitted only once it runs again.
- 10 Dec: user asked to stage the single-stream ablation (factorization off, same encoder, data and bits) on HYMISS: `ops/staged/2026-12-10-hymiss-*`, not queued. Estimated about 2,300 + 950 + 60 local h. Decoder matches la4_c35ltts (causal 80 ms, mixed data, 17.3M) so the comparison isolates factorization. Dry-run validation: only the account rule fails, as expected.

## 23 Dec: both RHYME runs finished during the login outage

Leonardo logins were suspended from 16 Dec evening to 23 Dec (CINECA security issue); jobs ran, the runner could not push. User restarted the runner on 23 Dec (`FACT_ENV` must be exported first: `$WORK` now points to RHYME).
- 25 Hz tokenizer `main25_c4_rd05`: 190K -> 400K over 20599 (24 h, to 286.6K), 20600 (24 h, resumed 285K, to 382.9K), 20601 (4.9 h, resumed 380K, finished 400K). About 53 h.
- Wide decoder `la4_c35ltts_big` (43.0M): 20605 (24 h, 0 -> 123.2K), 20606 (about 15 h, resumed 122.5K, finished 250K), 20608 (exited at once, already at 250K). About 5,100 steps/h on the first node, about 8,300 on the second.
- RHYME December use 281 -> 3,286 local h (of 6,153); total 8,664 of 56,000.
- Dev, paired against the 17.3M `la4_c35ltts` (see FROZEN.md): the wide decoder is better on every metric but by little (UTMOS +0.06/+0.07). Width is not the main cause of the UTMOS gap to FocalCodec-Stream (test gap -0.31 LS / -0.13 Emilia full view).
- 23 Dec, user: "cineca is up need to restart and queue". Queued the planned next step on RHYME: 25 Hz tokens, causal wide decoder with no lookahead (80 ms), mixed data, 250K (`2026-12-23-rhyme-train-wavedec_main25_c4_rd05_la0_c35ltts_big-p1/p2`, 24 h each, afterany) and its two dev evals (2 h each). Expected about 36-40 h, about 1,200 local h.

## 23 Dec: real-data guards (`fact/realdata.py`)

User: "every experiment should run on real data ... proper checks to ensure data used is real". Audit: no queue request, job script, log or result file (129 with recorded argv) ever used `--synthetic` or `--tiny`. Added: test-only modes refused unless FACT_TEST_MODE=1 and not a Slurm job; FaCT checkpoints trained on synthetic data or under 5M parameters refused by every consumer; eval sets and training/preprocessing manifests must look like recorded speech (checked on 73 LibriSpeech utterances, and refusing noise, tones, silence, repeats), with manifest sha256 and the check written to `<ckpt>/data_check.jsonl` and to eval result JSONs (`data`). `measure_ms` takes a given waveform. Codec frame rates are still measured on a noise probe (token count depends only on length).

## 28 Dec: no-GPU items done

User: "do the no-GPU items now". Done, no jobs queued: price of causality recomputed with the padding-fixed rows (CLAIMS section 7 updated); Shu et al. consistency scores from the existing swap tests; FocalCodec-Stream latency on our definition (80 ms, from its code); speaker-vector bit accounting. Tables in `results/tables/{price_of_causality,consistency_scores,latency_bits}.md`, numbers in FROZEN.md. Still needs GPU: decoding with an 8/4-bit speaker vector; a perturbation check of FocalCodec-Stream's latency (optional).

## 31 Dec: 25 Hz zero-lookahead decoder lost on dev

`wavedec_main25_c4_rd05_la0_c35ltts_big` finished 250K (part 2 ran 31 Dec 07:32-13:15 after the user lowered its limit to 9 h, which let it start). Dev: WER 24.4 / 17.5 (tokens only / full), UTMOS 2.12 / 2.58, against 11.5 / 10.4 and 3.07 / 3.23 for the 12.5 Hz wide la4 decoder (FROZEN.md). Not selected; no test evals queued. Open, needs approval: (a) tripwire run on `main25_c4_rd05` @400K (decoder-free CER and leak probes, 1 GPU) to see whether the 25 Hz tokenizer is sound; (b) a 25 Hz decoder with lookahead 4 (160 ms) to separate the two changes. The 80 ms target against FocalCodec-Stream is not reachable with this decoder design as trained.
- 31 Dec, user: "Run tokenizer check". Queued on RHYME: `2026-12-31-rhyme-tripwires-main25_c4_rd05-0400000` (1 GPU, 1 h limit; the 12.5 Hz run took under 30 min). `tripwires.sbatch` may now name RHYME. Reference, `main_c8_rd05` @400K: CER 0.200, tokens-only Δ 0.0257, content→voicing 0.740, prosody→pitch 0.689.
- 31 Dec: tokenizer check done (job 721224, COMPLETED). The 25 Hz tokenizer is sound and better than the 12.5 Hz one on every decoder-free measure (CER 0.121 vs 0.200; FROZEN.md). The dev loss is therefore from the zero-lookahead waveform decoder. Open, needs approval: 25 Hz wide decoder with lookahead 4 (160 ms), same recipe.
- 31 Dec, user: "Queue 160 ms decoder". Queued on RHYME: `2026-12-31-rhyme-train-wavedec_main25_c4_rd05_la4_c35ltts_big-p1/p2` (same wide decoder, data and steps as the la0 run; only `vocoder.lookahead` 0 -> 4, so 160 ms) and its two dev evals (`2026-12-31-rhyme-dev-main25_la4_c35ltts_big-*`, afterany p2). About 30 h of training, about 1,000 local h. Once part 1's step count is known, part 2's limit can be lowered through `ops/hold` (action timelimit) so it backfills.

## 31 Dec: decoder fix for 80 ms (code ready, staged, not queued)

User: "for ICML we need to fix decoder". Diagnosis: at 25 Hz with the iSTFT head, la0's 80 ms is token wait 20 + analysis window 20 + iSTFT overlap 40, with no real lookahead; FocalCodec-Stream spends its 80 ms on 60 ms of lookahead with a no-overlap head. At 12.5 Hz one future token (la4) gave almost all the gain (Emilia test tokens-only WER 15.7 -> 11.0; la8 10.7).
- Added `vocoder.head=linear` (WaveNeXt, Okamoto et al. 2023; the head FocalCodec-Stream uses): frame t -> samples [t*hop, (t+1)*hop), no overlap, clamp to [-1, 1]. Default stays `istft`; old checkpoints load and resume unchanged (the resume guard now fills defaults for options added later). Latency formula and perturbation tests updated: 25 Hz + linear head + 2 frames of lookahead (one future token) = 80 ms. Generator about 41.5M (the head is smaller), same dim 1024 / FFN 2048 / 8 layers.
- Staged in `ops/staged/2026-12-31b-rhyme-*` (4 files, validated): `wavedec_main25_c4_rd05_la2lin_c35ltts_big`, 2 parts, and two dev evals. Same data, steps, batch and width as the la0 / la4 runs. About 30 h, about 1,000 local h. Needs the user's go-ahead.
- Not changed: tokenizer, losses, discriminators, data. Untested risk: the linear head at hop 480 has only FocalCodec-Stream's result as evidence; no FaCT run yet.
- 31 Dec, user approved ("Yes"): the 80 ms linear-head run moved from `ops/staged/` to `ops/queue/` (`2026-12-31b-rhyme-*`: 2 training parts, 2 dev evals) on RHYME, alongside the 160 ms iSTFT run.
