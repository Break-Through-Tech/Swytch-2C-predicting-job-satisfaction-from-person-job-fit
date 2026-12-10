# NSCG Fit Check Summary (Issue #50)

- **Sample & outcome:** `n = 79,800`, very satisfied = `35,058` (`43.9%` unweighted, `44.1%` weighted)
- **Evaluation protocol:** 25 outer folds (`5x5` repeated stratified nested CV), split fingerprint `5f3e64630a`, `2,000` paired bootstraps, following `nscg_lr_baseline.py`
- **Leakage guard:** No `SAT*` or `JOBSATIS` features used

## Key Findings

- **Importance ratings (`FAC*`) account for most of the gain (`components_only - A1`):** Adding the nine `FAC*` ratings without fit terms increases ROC-AUC by **+0.0379** unweighted (`95% CI [0.0355, 0.0405]`, `p = 0.0000`, `25/25` folds) and **+0.0364** weighted (`[0.0295, 0.0427]`, `p = 0.0000`, `25/25` folds)—about 94% of the total `A2 - A1` lift (`+0.0404` unweighted / `+0.0393` weighted).
- **Fit terms add a small, consistent incremental lift (`A2 - components_only` and `A2 - shuffled_control`):**
  - `A2 - components_only`: **+0.0025** unweighted (`[0.0018, 0.0031]`, `p = 0.0000`, `25/25` folds) and **+0.0029** weighted (`[0.0008, 0.0049]`, `p = 0.0040`, `25/25` folds).
  - `A2 - shuffled_control`: **+0.0026** unweighted (`[0.0019, 0.0032]`, `p = 0.0000`, `25/25` folds) and **+0.0029** weighted (`[0.0009, 0.0050]`, `p = 0.0030`, `25/25` folds).
- **Takeaway:** Most of the predictive gain comes from personal work-value importance ratings rather than fit interaction terms alone, while person-job alignment adds a modest (~0.0025–0.0029 ROC-AUC) but consistent gain across all 25 folds.