# How stable is a conformal prediction set?

**Sangwoo Park • Department of Statistics, Inha University**  
Undergraduate research in multiclass classification

For one test point, I changed only the random draw used by adaptive prediction sets (APS). The set shrank from four labels to two. A single output such as `{2, 3}` hides how often the other two labels would appear.

![A step plot and inclusion probabilities for the four labels](figures/inclusion.png)

The two views give the same expected size, approximately **2.96 labels**. The bars measure how often a label enters the set as the test draw varies. They can sum to more than one. The figure reconstructs a selected example from rounded breakpoints in my report.

## Explore the work

| Question | Start here | Evidence |
|---|---|---|
| Can I calculate the probability of including each label without sampling a fine grid? | [01 · Label inclusion](notebooks/01_label_inclusion.ipynb) | Exact integration, followed by a direct numerical check |
| How much variation remains after integration? | [02 · Fold study](notebooks/02_fold_study.ipynb) | Archived summaries plus a fresh paired simulation |
| Did five-fold CV+ give smaller prediction sets? | [Gene expression case study](results/case-study.md) | One split per dataset, with [results at three coverage targets](results/genomics-5fold.csv) |

## What I found

A large change for one observation translated into a modest reduction in the variance of the **mean set size across runs**. In one experiment with 1,000 runs, each run averaged over 100 test observations. Integrating out the test draw reduced the sample variance by 4.9%, 3.4% and 2.0% for 5, 10 and 200 folds, respectively. Each pair evaluates the same fitted predictors.

![Paired sample variances for one draw and integration](figures/variance.png)

The [original summaries](results/archive.csv) come from two simulation designs. The design above uses 10 informative features, 90 noise features and class-center seed 354. The second design changes both the number of noise features and the class centers. Their difference cannot isolate the effect of either change.

## Run locally

The notebooks include saved output. To run them, use Python 3.12 from the repository root in a fresh virtual environment.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m src.demo
```

For interactive use, install JupyterLab in the same environment with `python -m pip install jupyterlab`, then run `jupyter lab`. Open either notebook under `notebooks/` and run all cells. No data download is needed.

- [Exact integration](src/aps.py) computes CV+ and pooled cross-conformal inclusion probabilities for a single label. The latter also averages over an independent tie randomizer.
- [Experiment](src/experiment.py) fits each model without its validation fold. The comparison pairs two evaluations of the same test rows, models and calibration scores.
- [Tests](tests/test_aps.py) check the order statistic, persistent ties, zero slopes, invalid inputs, label ordering and agreement with direct CV+ decisions.

## Scope and provenance

The integration function and archived statistics come from my two *Classification Simulation Random Prediction Set* notebooks. This edition includes a refactored simulation driver, explanatory examples, figures and tests. It fixes the random streams, uses stable label ordering for tied probabilities and shares test draws across fold counts. In the historical notebooks the center seed alone did not fix all of these draws. Fresh runs illustrate the design and will generally differ from the archived numbers.

The original study started with a question about the gap between the coverage bound for CV+ and observed coverage. These experiments give empirical evidence only. They do not establish a stronger bound. The [gene expression case study](results/case-study.md) uses archived five-fold CV+ results from my November 2026 lab presentation. The fold counts in the synthetic experiments vary by design.

## Reading

- Sadinle, Lei & Wasserman (2019). *Least Ambiguous Set-Valued Classifiers with Bounded Error Levels.*
- Romano, Sesia & Candès (2020). *Classification with Valid and Adaptive Coverage.*
- Barber, Candès, Ramdas & Tibshirani (2021). *Predictive Inference with the Jackknife+.*
