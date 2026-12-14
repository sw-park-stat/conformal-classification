# Did five-fold CV+ give smaller prediction sets?

I compared split conformal prediction with **five-fold CV+** on three gene expression datasets. At a 90% coverage target, CV+ gave smaller sets on Breast Cancer and Brain Tumor. Both methods averaged 1.0186 labels per sample on TCGA.

## Results at a 90% target

| Dataset | Train / test | Split coverage | CV+ coverage | Split mean size | CV+ mean size |
|---|---:|---:|---:|---:|---:|
| TCGA Pan-Cancer | 640 / 161 | 1.0000 | 0.9938 | 1.0186 | 1.0186 |
| Breast Cancer | 120 / 31 | 0.9677 | 1.0000 | 1.5484 | 1.2581 |
| Brain Tumor | 104 / 26 | 0.9615 | 0.9615 | 1.4615 | 1.2692 |

Coverage is the fraction of test cases whose prediction set contained the true label. Mean size is the average number of labels per test case. Each dataset had **one stratified train–test split**. The five folds were formed within the training pool.

The target mattered. On Brain Tumor, CV+ gave smaller sets at 90% but slightly larger sets at 95% (1.5000 vs. 1.4615). Both methods covered 25 of 26 test cases at both targets. I would repeat the comparison across new splits before drawing a general conclusion.

## Study design

- **Outer folds.** CV+ used five folds on each dataset. Split conformal reserved a quarter of the training pool for calibration.
- **Model selection.** I used L1-penalized logistic regression with the full feature set. Three-fold cross-validation and the one-standard-error rule selected the regularization parameter.
- **Data.** TCGA had 20,531 features. The two microarray datasets each had 54,675.

## Source

The [results at all three targets](genomics-5fold.csv) come from the five-fold CV+ tables in my November 16, 2026 lab presentation, *Gene Data Analysis: Split-Conformal vs. CV+*. Each split conformal baseline comes from the same table as its CV+ result. The CSV contains archived summaries for the 1-SE rule. The outer fold count is blank for split conformal.

The repository includes only aggregate results for this case study. The runnable notebooks use synthetic data.

[Back to the main project](../README.md)
