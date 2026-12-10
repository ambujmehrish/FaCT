# Information-theoretic framing for the paper (draft, 2026-11-30)

Decision (user, 30 Nov): no new theory. Use existing, citable theory, show how
FaCT fits it, and support it with analysis and measurements. The tokenizer is
not changed.

Status of every number below is stated next to it. Numbers from the
speaker-disjoint dev set are for analysis only; the paper reports test sets.

## 1. Problem statement (for Section 3 of the paper)

Notation: X is the speech signal, W its words, P its prosody targets
(quantized F0 and energy), S the speaker. The encoder gives content tokens
Z_c, prosody tokens Z_p (both 12.5 per second) and a residual message R. The
speaker vector comes from a separate enrolment clip.

Framework: the complexity-leakage-utility bottleneck (CLUB) of Razeghi,
Calmon, Gunduz and Voloshynovskiy (arXiv 2207.04895, eq. 7). For a wanted
attribute U, an unwanted attribute S' and the Markov chain (U, S') - X - Z:

    maximize  I(U; Z)   subject to   I(X; Z) <= R_z   and   I(S'; Z) <= R_s

It contains the information bottleneck (no leakage term) and the privacy
funnel (no utility term) as special cases.

FaCT is two such problems side by side, each stream's wanted attribute being
the other stream's unwanted one, plus a third stream with a rate limit only.

| CLUB term | Content stream Z_c | Prosody stream Z_p | Residual R | FaCT component |
|---|---|---|---|---|
| Complexity I(X;Z) <= R_z | 13 bits/frame | 9.29 bits/frame | 8 nats = 11.54 bits/frame | FSQ codebook size; capped Gaussian channel |
| Utility I(U;Z) | U = W | U = P | U = X (reconstruction) | CTC head; F0 and energy heads; decoder loss |
| Leakage I(S';Z) | S' = P | S' = W | none | gradient-reversal probes |

What is exact and what is not:

- Complexity is exact. Z_c and Z_p are deterministic functions of X with
  finite alphabets, so I(X;Z_c) <= H(Z_c) <= 13 bits per frame, and the same
  with 9.29 for Z_p. The residual passes through additive Gaussian noise under
  an amplitude bound, so its Shannon capacity caps I(X;R) at 8 nats per frame
  whatever the loss weights (fact/config.py, fact/modules/bottleneck.py).
  Total: the decoder receives at most 162 + 116 + 144 = 423 bits per second
  about X beyond the speaker vector.
- Utility is a lower bound. A CTC or classification head with cross-entropy
  CE gives I(U;Z) >= H(U) - CE (Barber and Agakov 2003).
- Leakage is not bounded by a probe. A probe shows what one family of readers
  can extract; see Section 2b.

## 2. Two existing results the analysis leans on

a. Least-privilege limit (Stadler, Kulynych, Gastpar, Papernot, Troncoso,
   ICML 2024, arXiv 2402.12235, Theorem 2). A representation that is useful
   for a task cannot keep leakage of every other attribute at zero; and it
   must at least leak what the task label itself reveals ("fundamental
   leakage"). Their theorem is stated for one discrete label per example, so
   for speech sequences we cite it as motivation, not as a proof. Consequence
   for the paper: report a trade-off point, never "no leakage", and separate
   leakage the words already imply from leakage beyond it.

b. Usable information (Xu, Zhao, Song, Stewart, Ermon, ICLR 2020, arXiv
   2002.10689). For a family V of predictors, I_V(Z -> Y) = H_V(Y) - H_V(Y|Z)
   is the drop in cross-entropy that the best member of V gets from seeing Z.
   Their Theorem 1 bounds the estimation error from N samples by
   4 * Rademacher(V) + 2B * sqrt(2 log(1/delta) / N). They also show that
   adversarial training minimizes I_V for the adversary's family only, and
   that features censored against one family can leak to another. Consequence
   for the paper: report probe results as cross-entropy gaps in bits for a
   named probe family, on held-out data, with a second, stronger family.

Related speech work to cite: AutoVC (ICML 2019, arXiv 1905.05879) and
SpeechSplit (ICML 2020, arXiv 2004.11284) argue from bottleneck size alone and
assume content, pitch, rhythm and speaker are independent; Yadavalli et al.
(arXiv 2512.16832) and Wolf et al. (2023) measure that prosody and text
overlap. FaCT differs in having declared rates and explicit leakage terms.

## 3. Measurements we already have

Run main_c8_rd05, 400K steps.

| Quantity | Value | Reference point | Data |
|---|---|---|---|
| Content rate, nominal / unigram entropy | 13 / 11.68 bits per frame | | dev, 28,623 tokens (unigram entropy is biased low at this sample size) |
| Prosody rate, nominal / unigram entropy | 9.29 / 8.54 bits per frame | | dev |
| Residual rate | <= 11.54 bits per frame | | by construction |
| Utility: content -> text, greedy CTC byte error rate | 0.200 | | dev |
| Utility: prosody -> pitch class accuracy | 0.689 | majority 0.052 | dev |
| Leakage: content -> pitch class accuracy | 0.039 | majority 0.052 | dev |
| Leakage: content -> F0 class accuracy | 0.431 | majority 0.432 | dev |
| Leakage: content -> voicing accuracy | 0.740 | majority 0.568 | dev |
| Residual -> pitch class accuracy | 0.042 | majority 0.052 | dev |
| Pitch moved by a +4 semitone prosody swap | +3.82 [3.79, 3.84] | target +4 | LibriSpeech test-clean, tokens only |
| Pitch moved by a +4 semitone content swap | -0.0002 [-0.0010, 0.0005] | target 0 | LibriSpeech test-clean, tokens only |
| Intonation ratio with flattened prosody tokens | 0.197 | target << 1 | LibriSpeech test-clean, tokens only |
| Content tokens unchanged under a +-4 semitone shift | 0.39 to 0.41 | Mimi 0.64 to 0.65, FocalCodec 12.5 Hz 0.35 to 0.36 | LibriSpeech test-clean |

Reading against the theory:

- Content -> pitch is at or below the majority baseline, and a content swap
  moves the output pitch by 0.000 semitones: no usable pitch information for
  this probe family or for the decoder.
- Content -> voicing is well above the baseline. Voicing is largely fixed by
  the phonemes, so this is the "fundamental leakage" of result 2a, and it is
  the example to show in the paper.
- About 60% of content tokens change when only the pitch changes. Token
  identity is therefore not pitch-invariant even though neither the probe nor
  the decoder can read pitch from it. The paper must report this; the usable-
  information reading (2b) is the honest way to state it.

## 4. Gaps before this can go in the paper

1. Probe results in bits. fact/eval/leakage.py reports accuracy only; add the
   held-out cross-entropy and the majority-prior cross-entropy so each cell is
   an I_V value. Run on the test sets, including prosody -> text and
   stream -> speaker, which are not in the stored results. One single-GPU job.
   Not queued; needs approval.
2. A second, stronger probe family (a small causal Transformer over the token
   sequence) next to the two-layer MLP, same data.
3. The same three coordinates for baselines with separate streams (FACodec,
   and Kanade or AugCodec if added), so the CLUB plane is a comparison.
4. Read Sections 4 and 5 of the CLUB paper (how its own deep variant trains
   the leakage term) before writing that FaCT's adversary matches it. Until
   then the adversary is tied to theory through result 2b only.

## 5. Claims to avoid

- That training provably reaches a disentangled solution.
- "Zero leakage" or "no pitch information in the content tokens".
- An upper bound on Shannon leakage derived from probes.

## 6. Evidence already on file: text-conditional entropy of the TTS tokens (10 Dec)

The two compute-matched TTS language models (300M, same data and steps)
logged held-out cross-entropy per stream at step 200K (logs
`fact-tts-train-62604671`, `-62604673`). Cross-entropy given text and prompt is
an upper bound on H(Z | text, prompt), a V-entropy for this model family.
Converted from nats per token at 12.5 Hz:

| Codec | stream 0 | stream 1 | total |
|---|---|---|---|
| FaCT (content, prosody) | 59.1 bps | 60.4 bps | 119.5 bps |
| Mimi-2 (codebook 1, codebook 2) | 30.0 bps | 59.6 bps | 89.6 bps |

Mimi-2's tokens are more predictable from text, yet its TTS is much worse
(test WER 8.5 vs 2.6). So "factorized tokens are easier to model" is not the
right claim: Mimi-2's tokens are predictable because they carry less
information (reconstruction WER 8%). A usable theory has to measure useful
information per bit, e.g. I_V(text -> Z) = H_V(Z) - H_V(Z | text) with one
model family, which needs unconditional token LMs (fact/eval/modelability.py)
per codec. Not yet run.
