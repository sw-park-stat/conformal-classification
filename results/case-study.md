# How many labels did the sets contain on real data?

I compared split conformal prediction with CV+ on three gene expression datasets. Both methods used randomized APS with L1-penalized logistic regression. A single stratified train–test split was used per dataset. Split conformal reserved a quarter of the training pool for calibration. When a prediction set was empty, the highest-probability label was added.

At a 90% target, the saved full-feature, one-standard-error results were:

| Dataset | Train / test | Split coverage | CV+ coverage | Split mean size | CV+ mean size |
|---|---:|---:|---:|---:|---:|
| TCGA Pan-Cancer | 640 / 161 | 0.9938 | 1.0000 | 1.0124 | 1.0311 |
| Breast Cancer | 120 / 31 | 0.9677 | 1.0000 | 1.4516 | 1.2903 |
| Brain Tumor | 104 / 26 | 0.9615 | 0.9615 | 1.2692 | 1.1538 |

Each mean is over the test observations in **one split**. CV+ returned smaller sets on the two smaller datasets. On TCGA the direction reversed, with both means close to one. These observations do not establish that one method consistently outperforms the other.

## Limits of the record

These are aggregate historical outputs. This repository contains no individual records and does not rerun the data analysis. The recorded fold assignments matter for interpretation.

- For Breast Cancer the archived code and validation counts show **five** outer folds. The report describes ten. The table therefore does not support a uniform ten-fold comparison.
- For Brain Tumor and TCGA the full-feature logs list ten outer folds despite a five-fold caption. The saved TCGA source also contains a malformed print statement after the model calculations. The logs provide historical evidence only.

A follow-up would fix the outer fold protocol, record the split indices, and repeat the same paired comparison across new splits. I would report the distribution of paired differences in set size alongside empirical coverage by class.

[Back to the main project](../README.md)
