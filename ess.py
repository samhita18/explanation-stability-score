"""Explanation Stability Score (ESS): how much SHAP attributions drift under small input
perturbations, and whether that drift signals unreliable predictions.

Same pipeline as ESS.ipynb, as a script with fixed random seeds so every number is
reproducible, plus the summary statistics reported in the README.

Usage:
    python ess.py                       # downloads Adult (OpenML id 1590) via scikit-learn
    python ess.py --arff dataset_1590.arff   # or use a local copy of the same file
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from scipy.stats import mannwhitneyu, spearmanr
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def load_adult(arff_path=None) -> pd.DataFrame:
    if arff_path is None:
        from sklearn.datasets import fetch_openml
        return fetch_openml(name="adult", version=2, as_frame=True).frame.copy()
    from sklearn.externals._arff import load  # liac-arff, as used by fetch_openml
    with open(arff_path) as fh:
        a = load(fh)
    cols = [n for n, _ in a["attributes"]]
    df = pd.DataFrame(a["data"], columns=cols)
    for name, typ in a["attributes"]:
        if isinstance(typ, list):
            df[name] = pd.Categorical(df[name], categories=typ)
        else:
            df[name] = pd.to_numeric(df[name])
    return df


def compute_ess_and_var(model, explainer, x, rng, K=10, lam=0.02):
    """ESS = mean L2 drift of the SHAP vector over K Gaussian perturbations (sd = lam, in
    standardised feature space). Also returns the variance of the predicted probability."""
    x = x.reshape(1, -1)
    tree = isinstance(explainer, shap.TreeExplainer)
    phi = explainer.shap_values(x, check_additivity=False) if tree else explainer.shap_values(x)
    phi_x = phi[1][0] if isinstance(phi, list) else phi[0]
    Xk = x + rng.normal(0, lam, size=(K, x.shape[1]))
    phi_k = explainer.shap_values(Xk, check_additivity=False) if tree else explainer.shap_values(Xk)
    if isinstance(phi_k, list):
        phi_k = phi_k[1]
    drift = np.linalg.norm(phi_k - phi_x, axis=1)
    return float(np.mean(drift)), float(np.var(model.predict_proba(Xk)[:, 1]))


def normalize(a):
    a = np.asarray(a)
    return (a - a.min()) / (a.max() - a.min())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arff", default=None)
    ap.add_argument("--n", type=int, default=100, help="test points to score")
    ap.add_argument("--seed", type=int, default=0, help="seed for SHAP background + perturbations")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(exist_ok=True)
    rng = np.random.default_rng(a.seed)
    plt.rcParams.update({"font.size": 11, "figure.dpi": 150})

    df = load_adult(a.arff)
    df["class"] = (df["class"] == ">50K").astype(int)
    df = pd.get_dummies(df, drop_first=True)
    X, y = df.drop("class", axis=1).values.astype(float), df["class"].values
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
    sc = StandardScaler()
    X_tr, X_te = sc.fit_transform(X_tr), sc.transform(X_te)

    models = {
        "Logistic Regression": LogisticRegression(max_iter=2000).fit(X_tr, y_tr),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42).fit(X_tr, y_tr),
        "XGBoost": xgb.XGBClassifier(objective="binary:logistic", eval_metric="logloss",
                                     random_state=42).fit(X_tr, y_tr),
    }
    report = {"n_rows": int(len(df)), "n_features": int(X.shape[1]), "n_test": int(len(y_te)),
              "ess_points": a.n, "seed": a.seed, "models": {}}

    plt.figure(figsize=(6, 5))
    for name, m in models.items():
        p = m.predict_proba(X_te)[:, 1]
        acc, auc = accuracy_score(y_te, m.predict(X_te)), roc_auc_score(y_te, p)
        report["models"][name] = {"accuracy": acc, "auc": auc}
        fpr, tpr, _ = roc_curve(y_te, p)
        plt.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
    plt.plot([0, 1], [0, 1], "k--", lw=0.8)
    plt.xlabel("False positive rate"); plt.ylabel("True positive rate")
    plt.title("Model ROC comparison"); plt.legend(); plt.tight_layout()
    plt.savefig(out / "roc.png"); plt.close()

    background = X_tr[rng.choice(X_tr.shape[0], 100, replace=False)]
    explainers = {
        "Logistic Regression": shap.LinearExplainer(models["Logistic Regression"], X_tr),
        "Random Forest": shap.TreeExplainer(models["Random Forest"], data=background, model_output="probability"),
        "XGBoost": shap.TreeExplainer(models["XGBoost"], data=background, model_output="probability"),
    }

    ess, var = {k: [] for k in models}, {k: [] for k in models}
    for i in range(a.n):
        for k in models:
            e, v = compute_ess_and_var(models[k], explainers[k], X_te[i], rng)
            ess[k].append(e); var[k].append(v)
        if (i + 1) % 25 == 0:
            print(f"  scored {i + 1}/{a.n}", flush=True)

    for k in models:
        rho, p = spearmanr(ess[k], var[k])
        report["models"][k].update({"ess_median": float(np.median(ess[k])),
                                    "ess_iqr": [float(np.percentile(ess[k], 25)), float(np.percentile(ess[k], 75))],
                                    "spearman_ess_vs_pred_variance": float(rho), "p_value": float(p)})

    plt.figure(figsize=(6, 5))
    plt.boxplot(list(ess.values()), tick_labels=["Logistic", "Random Forest", "XGBoost"])
    plt.ylabel("ESS (mean SHAP drift)"); plt.title("Explanation stability across models")
    plt.tight_layout(); plt.savefig(out / "ess_by_model.png"); plt.close()

    # reliability score for XGBoost, as in the notebook
    k = "XGBoost"
    rel = 0.5 * (1 - normalize(ess[k])) + 0.5 * (1 - normalize(var[k]))
    probs = models[k].predict_proba(X_te[:a.n])[:, 1]
    err = (models[k].predict(X_te[:a.n]) != y_te[:a.n]).astype(int)
    conf = np.abs(probs - 0.5)
    r_rel, p_rel = spearmanr(rel, err)
    r_conf, p_conf = spearmanr(conf, err)
    report["xgb_reliability"] = {
        "n_errors": int(err.sum()),
        "mean_reliability_correct": float(rel[err == 0].mean()),
        "mean_reliability_wrong": float(rel[err == 1].mean()),
        "spearman_reliability_vs_error": float(r_rel), "p_reliability": float(p_rel),
        "spearman_confidence_vs_error": float(r_conf), "p_confidence": float(p_conf),
        "spearman_ess_vs_distance_from_0.5": float(spearmanr(ess[k], conf)[0]),
        "mannwhitney_p_reliability_correct_vs_wrong": float(mannwhitneyu(rel[err == 0], rel[err == 1]).pvalue),
    }

    fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
    ax[0].scatter(ess[k], var[k], alpha=0.6); ax[0].set_xlabel("ESS"); ax[0].set_ylabel("Prediction variance")
    ax[0].set_title(f"XGBoost: ESS vs prediction variance (Spearman {report['models'][k]['spearman_ess_vs_pred_variance']:.2f})")
    ax[1].boxplot([rel[err == 0], rel[err == 1]], tick_labels=["Correct", "Wrong"]); ax[1].set_ylabel("Reliability")
    ax[1].set_title("Reliability by prediction outcome")
    ax[2].scatter(probs, ess[k], alpha=0.6); ax[2].axvline(0.5, ls="--")
    ax[2].set_xlabel("Predicted probability"); ax[2].set_ylabel("ESS"); ax[2].set_title("ESS vs decision boundary")
    for x_ in ax: x_.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(out / "xgb_reliability.png"); plt.close()

    (out / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
