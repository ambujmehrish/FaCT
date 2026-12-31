# Latency on one definition, and the speaker-vector bits (2026-12-28, no GPU)

## Algorithmic latency (worst case: input sample to the last output sample that depends on it)

| System | Rate | Terms | Latency | Source |
|---|---|---|---|---|
| FaCT 12.5 Hz, la0 | 0.279 kbps | token 60 + STFT 20 + iSTFT 40 | 120 ms | `fact/eval/latency.py`, perturbation-checked |
| FaCT 12.5 Hz, la4 | 0.279 kbps | + generator lookahead 80 | 200 ms | same |
| FaCT 12.5 Hz, la8 | 0.279 kbps | + generator lookahead 160 | 280 ms | same |
| FaCT 25 Hz, la0, iSTFT head | 0.557 kbps | token 20 + STFT 20 + iSTFT 40 | 80 ms | same; lost on dev (FROZEN.md, 31 Dec) |
| FaCT 25 Hz, la4, iSTFT head (queued) | 0.557 kbps | token 20 + STFT 20 + lookahead 80 + iSTFT 40 | 160 ms | same |
| FaCT 25 Hz, la2, linear head (staged) | 0.557 kbps | token 20 + STFT 20 + lookahead 40 | 80 ms | same; perturbation-checked in tests/test_latency.py |
| FocalCodec-Stream@50 (2k / 4k / 65k) | 0.55 / 0.60 / 0.80 kbps | one 4-frame chunk of 320 samples at 16 kHz | 80 ms | code at commit 912b7f2 (below) |
| Mimi | 0.275 (2 codebooks) | as reported by its authors | 80 ms | FocalCodec-Stream paper, Table 1 |

**FocalCodec-Stream on our definition: 80 ms, the same as its reported figure.** From its code
(`focalcodec/wavlm.py`, `focalcodec/codec.py`, commit 912b7f2):
- Every convolution (feature extractor, positional convolution, compressor, decompressor, ConvNeXt
  decoder) is left-padded, with no future context. The decoder replaces the iSTFT by a linear
  projection to `hop_length` samples per frame, so there is no overlap-add tail.
- Attention is block-chunked, not sliding: a frame attends up to the end of its own chunk
  (`end_idxes = ((i + chunk) // chunk) * chunk`). Lookahead is therefore 3 frames at most and does
  not add up over the 6 layers.
- `FocalCodec.latency = 1000 * chunk_size / sample_rate_input`, with `chunk_size` = 4 frames x 320
  samples = 1,280 samples = 80 ms. `test_causality` checks that chunk-by-chunk streaming gives the
  same tokens and audio as the offline pass. So the output for a chunk needs nothing beyond that
  chunk's last input sample. A sample at the start of a chunk waits 80 ms, which is our worst case.
- Not measured by perturbation here: the code was read, not run.

**What follows for the paper:**
- At 12.5 Hz, FaCT la4 (200 ms) is slower than FocalCodec-Stream (80 ms). The streaming claims must
  state this.
- The 25 Hz la0 iSTFT model met FocalCodec-Stream's 80 ms but lost on dev: its whole budget is
  overhead (token wait, analysis window, iSTFT overlap) with no real lookahead.
- 31 Dec: the linear (WaveNeXt) head, as in FocalCodec-Stream, removes the 40 ms overlap, so 2 frames
  of real lookahead fit in the same 80 ms (`vocoder.head=linear`, `vocoder.lookahead=2`). Not trained yet.

## Speaker vector: side information not in the token bitrate

FaCT decodes with one 256-d speaker vector computed from an enrolment utterance. FocalCodec-Stream,
Mimi and the other baselines get no side information. If the vector is sent once per speaker or
session, its cost spread over T seconds of speech is:

| Precision | Bits per vector | T = 7.42 s (one LibriSpeech test utterance, mean) | T = 30 s | T = 60 s | T = 10 min |
|---|---|---|---|---|---|
| float16 (as used now) | 4,096 | 552 bps | 137 bps | 68 bps | 6.8 bps |
| 8-bit (not evaluated) | 2,048 | 276 bps | 68 bps | 34 bps | 3.4 bps |
| 4-bit (not evaluated) | 1,024 | 138 bps | 34 bps | 17 bps | 1.7 bps |

LibriSpeech test-clean mean: 5.40 h over 2,620 utterances. The Emilia test-set duration is not
recorded in the repo.

**What follows for the paper:**
- Sent once per utterance at float16, the vector doubles the 25 Hz token rate (0.557 to 1.11 kbps).
  So the paper must not imply per-utterance transmission is free.
- Wording: "0.557 kbps tokens, plus a 256-d speaker vector sent once per speaker". Report the
  float16 cost and the 60 s amortized figure.
- Two results already bound what the vector carries:
  - the WER ties hold without enrolment (enrolment ablation, CLAIMS section 8);
  - the vector moves pitch by only about 0.07 st (factorization run, `vc` condition).
- Left, needs GPU evals: decode with the vector quantized to 8 and 4 bits and report the quality
  change (the "quantize the enrolment vector" item).
