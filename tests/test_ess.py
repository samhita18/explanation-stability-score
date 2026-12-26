"""Checks of the score itself on a small made-up dataset, and of the README against the saved report."""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest
import shap
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ess import compute_ess_and_var, load_adult, normalize  # noqa: E402

REPORT = json.loads((ROOT / "results" / "report.json").read_text())


@pytest.fixture(scope="module")
def linear():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 4))
    model = LogisticRegression().fit(X, X[:, 0] + rng.normal(size=400) > 0)
    return X, model, shap.LinearExplainer(model, X)


def ess(linear, seed=1, **kw):
    X, model, explainer = linear
    return compute_ess_and_var(model, explainer, X[0], np.random.default_rng(seed), **kw)


def test_no_noise_means_no_drift(linear):
    assert ess(linear, lam=0) == pytest.approx((0, 0), abs=1e-12)


def test_matches_the_formula_for_a_linear_model(linear):
    # SHAP of a linear model is coef * (x - mean), so the drift is |coef * noise|
    X, model, _ = linear
    noise = np.random.default_rng(1).normal(0, .02, size=(10, 4))
    by_hand = np.linalg.norm(model.coef_[0] * noise, axis=1).mean()
    assert ess(linear)[0] == pytest.approx(by_hand)


def test_more_noise_gives_more_drift(linear):
    assert ess(linear, lam=.01)[0] < ess(linear, lam=.02)[0] < ess(linear, lam=.1)[0]


def test_normalize():
    assert normalize([2, 4, 3]).tolist() == [0, 1, .5]


def test_local_arff_file_is_read_with_its_types(tmp_path):
    f = tmp_path / "a.arff"
    f.write_text("@RELATION a\n@ATTRIBUTE age REAL\n@ATTRIBUTE class {<=50K,>50K}\n@DATA\n39,<=50K\n52,>50K\n")
    df = load_adult(f)
    assert df["age"].tolist() == [39, 52] and list(df["class"].cat.categories) == ["<=50K", ">50K"]


@pytest.mark.parametrize("name", REPORT["models"])
def test_readme_table_matches_the_report(name):
    line = next(x for x in (ROOT / "README.md").read_text(encoding="utf-8").splitlines() if x.startswith(f"| {name}"))
    accuracy, auc, median, rho = [float(n) for n in re.findall(r"\d+\.\d+", line)]
    m = REPORT["models"][name]
    assert (accuracy, auc) == pytest.approx((100 * m["accuracy"], m["auc"]), abs=.051)
    assert auc == pytest.approx(m["auc"], abs=.0006)
    assert median == pytest.approx(m["ess_median"], abs=.0006)
    assert rho == pytest.approx(m["spearman_ess_vs_pred_variance"], abs=.006)
