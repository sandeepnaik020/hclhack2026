# Controlled noise experiment: SHAP filtering on the `type` label

## Decision rule (fixed BEFORE running on the test set)
At a given noise level, SHAP filtering (Set B: out-of-fold shap_true > 0) is declared
better than training on all noisy data (Set A) only if, on the untouched, clean TEST split:
1. its mean macro F1 over 3 seeds (42, 43, 44) is higher, AND
2. the paired bootstrap 95% CI (1,000 resamples) of the macro-F1 difference (B minus A),
   seed 42, is entirely above 0, AND
3. McNemar's test (continuity-corrected) on per-ticket correct/incorrect, seed 42, gives p < 0.05.
Otherwise we report "no significant difference" (or that A is better).

## Results (test split n=3392, clean labels; 3 seeds; Model A = TF-IDF + LR)

### Did SHAP find the flipped labels? (mean ± std over seeds)
| Noise | Removed | Precision | Recall |
|---|---|---|---|
| 10% | 1709 | 0.77 ± 0.00 | 0.72 ± 0.00 |
| 20% | 3187 | 0.83 ± 0.01 | 0.72 ± 0.01 |
| 30% | 4664 | 0.86 ± 0.00 | 0.72 ± 0.00 |
| 40% | 5980 | 0.86 ± 0.00 | 0.70 ± 0.00 |

### Did filtering improve the classifier? (macro F1, mean ± std over seeds)
| Noise | A: all noisy | B: SHAP-filtered | Oracle: flips removed | B − A [95% CI, seed 42] | McNemar p (seed 42) | Gain recovered vs oracle | Verdict |
|---|---|---|---|---|---|---|---|
| 10% | 0.789 ± 0.004 | 0.793 ± 0.003 | 0.796 ± 0.002 | +0.004 [-0.001, +0.014] | 0.5869 | 56% | no significant difference |
| 20% | 0.772 ± 0.007 | 0.782 ± 0.004 | 0.795 ± 0.003 | +0.010 [+0.000, +0.018] | 0.6323 | 41% | no significant difference |
| 30% | 0.748 ± 0.004 | 0.767 ± 0.003 | 0.794 ± 0.001 | +0.019 [+0.002, +0.024] | 0.0941 | 42% | no significant difference |
| 40% | 0.719 ± 0.000 | 0.757 ± 0.006 | 0.794 ± 0.004 | +0.038 [+0.022, +0.047] | 0.0001 | 51% | **B better** |
