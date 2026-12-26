# Applied Machine Learning (Basic) - project

**From molecule to prediction: solubility, Lipinski's rule and type 2 diabetes screening**

Open `AML_Project_Solubility_Lipinski_T2DM.ipynb` (already executed: every output, figure and number you see in the text was produced by this run). The same notebook as a plain script (jupytext "percent" format, one `# %%` per cell) is `AML_Project_Solubility_Lipinski_T2DM.py`.

## What is in the notebook

| Part | Sections | Question | Headline result |
|---|---|---|---|
| A | 1-12 | Predict aqueous solubility logS (regression) and "poorly soluble?" (classification), ESOL data, 1117 molecules | Tuned SVR, test RMSE 0.70 (95 % CI 0.59-0.82), R² 0.91 (random split); 0.61 (0.51-0.71) on a scaffold split; classical 4-descriptor equation 1.20, mean predictor 2.29 |
| B | 13-16 | Does a molecule violate Lipinski's rule of five, from structure alone? 30,000 ZINC molecules | Leakage demo (accuracy 1.000); honest PR-AUC 0.47 (0.38-0.56) random split and 0.29 (0.20-0.38) scaffold split, chance 0.016 |
| C | 17-20 | Which library molecules are ADME-favourable *and* similar to 21 approved T2DM drugs? | 75.6 % of the library ADME-favourable; 253 in the top 1 % of similarity (best 0.47); similarity validated: leave-one-drug-out AUC 0.80, leave-class-out 0.38 |

## How the lecturer's material maps to the notebook

| In the course notebooks / slides | Where it is here |
|---|---|
| EDA checklist: dimensions, types, statistics, class distribution, correlations, skew, plots | 2, 4 (figures 01-03) |
| Data cleaning | 3 (molecule level: parsing, duplicates), 5 (descriptor level, `DescriptorCleaner`) |
| Scaling: MinMax, Standard, Normalizer, Binarizer; `fit` on train, `transform` on test | 6 (figure 04) |
| Linear regression: normal equation, scikit-learn, gradient descent; learning rate | 7 (figures 05-06), also checked on `dataset-linear-regression.csv` |
| Feature selection: SelectKBest, RFE, ExtraTrees importance, PCA | 8 (figures 07-09) |
| Resampling: hold-out, k-fold, LOOCV, ShuffleSplit; seeds; "if in doubt, 10-fold" | 9 (figure 10) |
| Metrics: MAE/MSE/R² (negated scorers), accuracy/log-loss/AUC, two confusion matrices, classification report | 10 (figures 11-13) |
| Comparing algorithms with one harness (same folds, boxplots) | 11 (figures 14-15) |
| Grid search vs. random search; "best only among typed values" | 12a (figure 16), 12b |
| Beyond the course | scaffold split, nested CV, bootstrap CIs, applicability domain (12b-12c, figures 17-19); leakage trap and PR-AUC (Part B); validation of a similarity score by leave-one-drug-out / leave-class-out (Part C, figure 24) |

## Folders

* `data/` - `delaney.csv` (ESOL, from the DeepChem repository) and the lecturer's `dataset-linear-regression.csv` (optional check in section 7). The ZINC250k table (22 MB) is **downloaded on the first run** into `data/`.
* `figures/` - the 25 figures of the notebook. `results/` - `ladder_random_vs_scaffold.csv`, `zinc_lipinski_final_test.csv`, `t2dm_top_candidates.csv`.
* `cache/` (created on the first run) - the slow descriptor calculations, so that a second run takes a few minutes less.

## Running it

`Run all`, about 10 minutes on two CPU cores with an internet connection for the first run (RDKit is installed by the first cell if missing; the two tables are downloaded once). Everything is seeded (`SEED = 42`); two complete cold runs gave identical results apart from timings. Tested with Python 3.13, numpy 2.5, pandas 3.0, scikit-learn 1.9, scipy 1.18, matplotlib 3.11, RDKit 2026.09.

