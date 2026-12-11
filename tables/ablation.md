# Table. Component ablations (pooled NMAE)

| Variant | 24 h | 48 h | 72 h | 96 h | 168 h | Mean |
|---|---|---|---|---|---|---|
| Full model | 0.0499 | 0.0592 | 0.0652 | 0.0701 | 0.0792 | 0.0647 |
| w/o P-SD | 0.0505 | 0.0602 | 0.0667 | 0.0717 | 0.0812 | 0.0661 |
| w/o Anchor | 0.0502 | 0.0596 | 0.0661 | 0.0703 | 0.0813 | 0.0655 |
| w/o Cond | 0.0505 | 0.0601 | 0.0668 | 0.0716 | 0.0818 | 0.0662 |
| w/o EESM | 0.0501 | 0.0597 | 0.0658 | 0.0707 | 0.0795 | 0.0652 |
| w/o Patch Attn | 0.0519 | 0.0612 | 0.0681 | 0.0723 | 0.0811 | 0.0669 |
| w/o Free Assembly | 0.0551 | 0.0651 | 0.0724 | 0.0740 | 0.0836 | 0.0700 |
| Restore Zero-Init | 0.0498 | 0.0590 | 0.0653 | 0.0707 | 0.0793 | 0.0648 |
| Restore Week Base | 0.0504 | 0.0596 | 0.0659 | 0.0702 | 0.0791 | 0.0650 |

Note: `w/o Linear` is omitted — the original checkpoints were identical to the full model (the flag was not applied during that run). Retrain with `python train.py --variant no_linear` to obtain a valid row.
