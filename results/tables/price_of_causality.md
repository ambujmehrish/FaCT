# Price of causality (test sets, flow decoder)

Δ = non-causal minus causal, paired per utterance, 95% bootstrap CI (2,000 resamples; WER is the difference of corpus WERs); * = CI excludes 0. Both arms: same recipe except causality, same vocoder, T=0.3 / CFG=2.0, speaker reference = another utterance. Built by scripts/price_of_causality.py.

## LibriSpeech test-clean

| view | non-causal arm | causal WER % | non-causal WER % | ΔWER % | ΔUTMOS | ΔSIM | ΔPESQ-WB | ΔSTOI | n |
|---|---|---|---|---|---|---|---|---|---|
| tokens + residual | non-causal, padding fixed | 10.80 [9.94, 11.71] | 3.57 [3.27, 3.93] | -7.23 [-8.09, -6.44]* | +0.281 [+0.259, +0.305]* | -0.029 [-0.031, -0.028]* | -0.056 [-0.062, -0.050]* | -0.003 [-0.005, -0.001]* | 2620 |
| tokens + residual | non-causal, padding bug (old) | 10.80 [9.94, 11.71] | 3.68 [3.24, 4.33] | -7.12 [-8.03, -6.24]* | +0.277 [+0.254, +0.298]* | -0.030 [-0.032, -0.028]* | -0.057 [-0.063, -0.051]* | -0.004 [-0.007, -0.002]* | 2620 |
| tokens only | non-causal, padding fixed | 15.79 [14.81, 16.76] | 3.98 [3.75, 4.21] | -11.81 [-12.75, -10.84]* | +0.490 [+0.466, +0.513]* | -0.024 [-0.026, -0.022]* | -0.009 [-0.014, -0.005]* | -0.002 [-0.006, +0.000] | 2620 |
| tokens only | non-causal, padding bug (old) | 15.79 [14.81, 16.76] | 4.03 [3.79, 4.29] | -11.76 [-12.73, -10.80]* | +0.485 [+0.462, +0.509]* | -0.025 [-0.027, -0.023]* | -0.018 [-0.022, -0.014]* | -0.013 [-0.016, -0.010]* | 2620 |

## Emilia test

| view | non-causal arm | causal WER % | non-causal WER % | ΔWER % | ΔUTMOS | ΔSIM | ΔPESQ-WB | ΔSTOI | n |
|---|---|---|---|---|---|---|---|---|---|
| tokens + residual | non-causal, padding fixed | 13.79 [13.18, 14.46] | 8.87 [8.45, 9.33] | -4.91 [-5.44, -4.40]* | +0.286 [+0.271, +0.302]* | -0.019 [-0.020, -0.018]* | -0.057 [-0.062, -0.053]* | -0.010 [-0.011, -0.008]* | 3783 |
| tokens + residual | non-causal, padding bug (old) | 13.79 [13.18, 14.46] | 8.86 [8.45, 9.30] | -4.93 [-5.45, -4.40]* | +0.246 [+0.230, +0.262]* | -0.020 [-0.021, -0.019]* | -0.053 [-0.058, -0.048]* | -0.011 [-0.013, -0.010]* | 3783 |
| tokens only | non-causal, padding fixed | 19.56 [18.83, 20.34] | 10.11 [9.64, 10.61] | -9.45 [-10.06, -8.79]* | +0.538 [+0.522, +0.554]* | -0.017 [-0.018, -0.015]* | -0.000 [-0.004, +0.004] | -0.006 [-0.008, -0.004]* | 3783 |
| tokens only | non-causal, padding bug (old) | 19.56 [18.83, 20.34] | 10.04 [9.55, 10.50] | -9.52 [-10.14, -8.91]* | +0.505 [+0.489, +0.521]* | -0.018 [-0.020, -0.017]* | -0.008 [-0.011, -0.004]* | -0.016 [-0.018, -0.014]* | 3783 |
