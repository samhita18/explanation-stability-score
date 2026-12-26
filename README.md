# Explanation Stability Score (ESS)

[![tests](https://github.com/samhita18/explanation-stability-score/actions/workflows/tests.yml/badge.svg)](https://github.com/samhita18/explanation-stability-score/actions/workflows/tests.yml)

**Can you trust a model's explanation if it changes when the input barely changes?**

SHAP is widely used to explain individual predictions. But if a tiny, meaningless nudge to the input reshuffles the explanation, that explanation isn't reliable. This project defines the **Explanation Stability Score (ESS)** to measure that drift, compares it across three model families, and tests whether unstable explanations flag predictions that are more likely to be wrong.

## Method

- **Data:** Adult Census Income (OpenML id 1590): 48,842 people, 97 features after one-hot encoding, predicting whether income exceeds $50K. 80/20 train/test split, standardised features.
- **Models:** Logistic Regression, Random Forest (200 trees), XGBoost.
- **ESS:** for each test point *x*, add small Gaussian noise (σ = 0.02 in standardised units) K = 10 times. ESS is the average L2 distance between the SHAP vector of *x* and the SHAP vectors of the perturbed copies. Higher means a less stable explanation.
- **Prediction variance:** variance of the predicted probability across the same 10 perturbed copies.
- **Reliability score:** `0.5·(1 − ESS_norm) + 0.5·(1 − variance_norm)`, tested against whether the prediction was actually wrong.

## Results

| Model | Accuracy | AUC | Median ESS | ESS vs prediction variance (Spearman ρ) |
|---|---:|---:|---:|---:|
| Logistic Regression | 85.4% | 0.910 | 0.059 | 0.08 (n.s.) |
| Random Forest | 85.9% | 0.909 | 0.004 | 0.86 |
| XGBoost | **87.8%** | **0.931** | 0.090 | 0.88 |

ESS was computed on 100 test points per model with a fixed seed (`results/report.json`).

**Key findings**

1. **Similar accuracy, very different explanation stability.** All three models sit within ~2.5 accuracy points, but XGBoost's explanations drift about 20× more than Random Forest's (median ESS 0.090 vs 0.004), and its drift varies widely from point to point.
2. **For the tree models, explanation drift and prediction instability go together** (ρ ≈ 0.86–0.88). For logistic regression the two are unrelated (ρ = 0.08): its explanation shifts by about the same amount everywhere, whether or not the prediction moves.
3. **Explanations tend to be less stable closer to the decision boundary.** For XGBoost, ESS correlates with distance from p = 0.5 at ρ = −0.67, which partly supports the original hypothesis. The pattern is driven mostly by confident negatives (p ≈ 0), which are very stable; a few highly confident positives (p ≈ 1) also show large drift.
4. **The reliability score separates right from wrong predictions, but plain confidence does it better.** Wrong predictions have lower reliability (0.79 vs 0.83, Mann-Whitney p = 0.046), but |p − 0.5| correlates more strongly with errors (ρ = −0.33) than the ESS-based score (ρ = −0.20). ESS adds information about *why* a prediction is fragile, but on its own it isn't a better error detector than confidence.

## Limitations

- ESS is measured on 100 test points and 11 XGBoost errors, so the error-detection results are indicative only.
- SHAP values for logistic regression are in log-odds units, while the tree models are explained in probability units, so absolute ESS levels aren't strictly comparable across model types. Within-model comparisons are unaffected.
- Gaussian noise is also added to one-hot features, which creates inputs that can't occur in real data. A category-aware perturbation would be the natural next step.

## Files

```
ESS.ipynb          original analysis notebook
ess.py             the same pipeline as a script, with fixed seeds and summary statistics
tests/             checks of the score and of the table above
results/           roc.png, ess_by_model.png, xgb_reliability.png, report.json
```

## Run

```
pip install -r requirements.txt
python ess.py                  # fetches the Adult dataset from OpenML
python ess.py --n 500          # score more test points
pip install pytest && python -m pytest -q
```

## Stack

Python · scikit-learn · XGBoost · SHAP · SciPy · pandas · Matplotlib

## Contact

[LinkedIn](https://linkedin.com/in/harisamhita) · hari.samhita18@gmail.com
