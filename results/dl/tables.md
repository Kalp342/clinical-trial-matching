## Table 1. Test50 (TREC 2022, held out). Mean ± s.d. over 3 seeds

| System | nDCG@10 search pool | P@10 search pool | nDCG@10 labelled pool | Macro-F1 | Trainable params | Train min | Judge sec / patient |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Search only, no judge | 0.598 | 0.484 | – | – | – | – | – |
| Jev trial judge (hosted) | 0.740 | 0.654 | 0.858 | 0.639 | – | – | 2 (API) |
| Luna trial judge (hosted) | 0.746 | 0.660 | 0.858 | 0.590 | – | – | 48 (API) |
| Zero-shot MedCPT cross-encoder | 0.653 | 0.524 | 0.721 | – | 0 | 0.0 | 0.03 |
| Fine-tuned cross-encoder (full) | 0.666 ± 0.007 | 0.558 ± 0.007 | 0.791 ± 0.004 | 0.526 ± 0.019 | 109,484,547 | 5.1 ± 0.0 | 0.03 ± 0.00 |
| Fine-tuned cross-encoder (LoRA) | 0.651 ± 0.001 | 0.534 ± 0.009 | 0.766 ± 0.013 | 0.479 ± 0.017 | 592,131 | 4.5 ± 0.0 | 0.03 ± 0.00 |

## Table 2. Paired difference on test50 search pool, 95% bootstrap interval over patients

| System | vs Jev trial judge | vs Luna trial judge |
| --- | --- | --- |
| Zero-shot MedCPT cross-encoder | -0.087 [-0.136, -0.039] | -0.093 [-0.140, -0.045] |
| Fine-tuned cross-encoder (full) | -0.074 [-0.105, -0.045] | -0.080 [-0.116, -0.045] |
| Fine-tuned cross-encoder (LoRA) | -0.089 [-0.124, -0.054] | -0.095 [-0.131, -0.057] |

## Table 3. Amount of training data (full fine-tuning, nested patient subsets)

| Training patients | Training pairs | Val nDCG@10 | Test nDCG@10 search | Test nDCG@10 labelled |
| --- | --- | --- | --- | --- |
| 10 | 4,634 | 0.611 ± 0.014 | 0.642 ± 0.015 | 0.756 ± 0.004 |
| 25 | 11,861 | 0.652 ± 0.016 | 0.661 ± 0.003 | 0.785 ± 0.004 |
| 40 | 18,925 | 0.681 ± 0.004 | 0.682 ± 0.007 | 0.792 ± 0.006 |
| 60 | 28,668 | 0.669 ± 0.006 | 0.666 ± 0.007 | 0.791 ± 0.004 |

## Table 4. Same training pairs, different targets (distillation from Jev)

| Targets | Training pairs | Test nDCG@10 search | Test nDCG@10 labelled | Macro-F1 |
| --- | --- | --- | --- | --- |
| TREC labels | 3,322 | 0.653 ± 0.007 | 0.772 ± 0.009 | 0.510 ± 0.012 |
| Jev probabilities | 3,322 | 0.658 ± 0.005 | 0.775 ± 0.008 | 0.512 ± 0.014 |

## Table 5. Share of labelled-pool trials judged eligible, by true TREC label (test50)

| Judge | Eligible | Excluded | Not relevant |
| --- | --- | --- | --- |
| Jev trial judge (hosted) | 52% | 9% | 3% |
| Luna trial judge (hosted) | 39% | 4% | 2% |
| Fine-tuned cross-encoder (full) | 44% | 23% | 3% |
| Fine-tuned cross-encoder (LoRA) | 40% | 27% | 3% |

## Table 6. Trial text format, full fine-tuning, 3 seeds (test50)

| Trial text | nDCG@10 search | nDCG@10 labelled | Macro-F1 | Eligible judged eligible | Excluded judged eligible |
| --- | --- | --- | --- | --- | --- |
| Original order (summary before criteria) | 0.666 ± 0.007 | 0.791 ± 0.004 | 0.526 ± 0.019 | 44% | 23% |
| Criteria first, 80 words each | 0.664 ± 0.009 | 0.799 ± 0.001 | 0.554 ± 0.017 | 46% | 24% |

Inputs over 512 tokens: 37%. Exclusion heading inside the 512-token window: 81% (original order), 100% (criteria first).

## Table 7. Capacity study, 3 seeds (test50)

| Variant | Trainable params | Min / run | Final train loss | Val nDCG@10 | Test nDCG@10 | Labelled nDCG@10 | Macro-F1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| LoRA r4 (q, v) | 149,763 | 4.5 ± 0.0 | 0.71 ± 0.01 | 0.624 ± 0.014 | 0.650 ± 0.006 | 0.752 ± 0.008 | 0.440 ± 0.008 |
| LoRA r16 (q, v) | 592,131 | 4.5 ± 0.0 | 0.67 ± 0.01 | 0.638 ± 0.013 | 0.651 ± 0.001 | 0.766 ± 0.013 | 0.479 ± 0.017 |
| LoRA r64 (q, v) | 2,361,603 | 4.5 ± 0.0 | 0.63 ± 0.01 | 0.658 ± 0.007 | 0.663 ± 0.008 | 0.771 ± 0.006 | 0.511 ± 0.018 |
| LoRA r16 (all layers) | 2,681,091 | 6.7 ± 0.0 | 0.60 ± 0.01 | 0.648 ± 0.006 | 0.650 ± 0.009 | 0.782 ± 0.010 | 0.525 ± 0.023 |
| Full fine-tuning | 109,484,547 | 5.1 ± 0.0 | 0.54 ± 0.01 | 0.669 ± 0.006 | 0.666 ± 0.007 | 0.791 ± 0.004 | 0.526 ± 0.019 |
