# Consistency of the prosody codes for pitch (Shu et al., ICLR 2020, adapted)

Test sets, pitch shifts of ±4 st (WORLD), decoded swaps. c = 1 − E[d_content²]/E[d_both²] (1 = the content codes never move pitch); transfer = share of the applied shift reproduced by swapping only the prosody codes; full swap = the same with both streams swapped; ΔWER = prosody swap minus reconstruction (corpus WER, paired). 95% bootstrap CIs over pairs / utterances, 2,000 resamples; * = ΔWER CI excludes 0. Normalizer is the applied shift s, not Shu et al.'s i.i.d. pairs. Built by scripts/consistency_scores.py.

| codec | test set | view | c(prosody; pitch) | transfer | full swap | ΔWER % (prosody swap) | pairs |
|---|---|---|---|---|---|---|---|
| FaCT main_c8_rd05 | LibriSpeech | tokens only | 1.000 [1.000, 1.000] | 0.947 [0.942, 0.952] | 0.947 [0.943, 0.952] | +0.16 [-0.01, +0.33] | 5152 |
| FaCT main_c8_rd05 | LibriSpeech | tokens + residual | 1.000 [1.000, 1.000] | 0.939 [0.934, 0.944] | 0.943 [0.938, 0.948] | +0.02 [-0.17, +0.20] | 5170 |
| FACodec | LibriSpeech | no detail codes | 1.000 [1.000, 1.000] | 0.773 [0.766, 0.780] | 0.826 [0.819, 0.833] | +0.53 [+0.14, +0.94]* | 5210 |
| FACodec | LibriSpeech | all codes | 1.000 [1.000, 1.000] | 0.002 [0.002, 0.003] | 0.004 [0.003, 0.004] | +0.41 [-0.01, +0.83] | 5239 |
| FACodec | Emilia | no detail codes | 1.000 [1.000, 1.000] | 0.828 [0.824, 0.831] | 0.865 [0.862, 0.868] | +0.30 [+0.11, +0.49]* | 7553 |
| FACodec | Emilia | all codes | 1.000 [1.000, 1.000] | 0.003 [0.002, 0.004] | 0.004 [0.003, 0.005] | +0.13 [+0.01, +0.25]* | 7564 |
