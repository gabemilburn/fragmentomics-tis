import numpy as np
import pandas as pd
import pytest

from p1 import data, metrics, models, splits
from p1.evaluate import manifest

K = 7


@pytest.fixture(scope="module")
def ds():
    return data.load("B3")


def test_feature_counts_and_nesting():
    m = data.feature_manifest()
    assert m.groupby("modality").size().to_dict() == data.config()["expected_modality_counts"]
    sizes = [len(data.feature_columns(s)) for s in ("B1", "B2", "B3")]
    assert sizes == [985, 1536, 2322]
    assert set(data.feature_columns("B1")) < set(data.feature_columns("B2")) < set(data.feature_columns("B3"))


def test_no_identifiers_or_labels_in_features():
    cols = set(data.feature_columns("B3"))
    assert not cols & {"id", "Tumor_Type", "Unnamed: 0"}


def test_patient_map_complete(ds):
    _, y, pm = ds
    assert pm.patient.notna().all() and len(pm) == 226
    assert (pm.groupby("patient").label.nunique() == 1).all()


def test_outer_splits_grouped_and_complete(ds):
    _, y, pm = ds
    man = manifest()
    assert splits.verify(man, K)["outer_partitions"] == 25
    assert (man[["id", "patient"]].drop_duplicates().id.to_numpy() == pm.id.to_numpy()).all()


def test_learning_curve_subsets_nested_and_inside_train(ds):
    _, y, pm = ds
    g = pm.patient.to_numpy()
    for r, f, tr, te in splits.outer_splits(manifest()):
        sub = splits.lc_subsets(y, g, tr, splits.inner_seed(r, f))
        fr = sorted(sub)
        assert all(set(sub[a]) <= set(sub[b]) for a, b in zip(fr, fr[1:]))
        assert set(sub[1.0]) == set(tr) and not set(sub[fr[0]]) & set(te)
        assert all(len(np.unique(y[s])) == K for s in sub.values())


def test_candidates_reference_first_and_bounded():
    for name, cfg in data.config()["models"].items():
        c = models.candidates(name)
        assert c[0] == cfg["reference"] and len(c) <= 12 and len({str(x) for x in c}) == len(c)


def test_preprocessing_fit_on_training_only():
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(70, 20)), np.arange(70) % K
    est = models.build("logreg_l2", {"C": 1}, 0).fit(X[:50], y[:50])
    assert np.allclose(est.named_steps["standardscaler"].mean_, X[:50].mean(0))
    pca = models.build("logreg_l2", {"C": 1}, 0, pca=5).fit(X[:50], y[:50])
    assert pca.named_steps["pca"].n_samples_ == 50


def test_svm_gamma_matches_sklearn_scale():
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(40, 6)), np.arange(40) % 3
    est = models.GammaScaledSVC(C=1, gamma_mult=1).fit(X, y)
    assert np.isclose(est.gamma_, 1 / (6 * X.var()))


def test_metric_class_alignment():
    y = np.array([0, 1, 2, 3, 4, 5, 6])
    proba = np.eye(K)[[1, 1, 2, 3, 4, 5, 6]] * 0.6 + np.eye(K)[y] * 0.3 + 0.1 / K
    s = metrics.scores(y, proba.argmax(1), proba, K)
    assert s["top1"] == pytest.approx(6 / 7) and s["top2"] == 1.0


def test_kernel_heads_match_reference_solvers():
    from sklearn.kernel_ridge import KernelRidge
    from sklearn.linear_model import LogisticRegression
    from p1 import kernels
    rng = np.random.default_rng(0)
    X, y, Xt = rng.normal(size=(60, 40)), np.repeat(np.arange(3), 20), rng.normal(size=(15, 40))
    for kern, mult in [("linear", None), ("rbf", 0.5), ("laplacian", 1.0)]:
        krr = kernels.KernelRidgeClassifier(kernel=kern, gamma_mult=mult, lam=0.3).fit(X, y)
        ref = KernelRidge(alpha=0.3, kernel="precomputed").fit(krr._k(X), np.eye(3)[y])
        assert np.allclose(krr.decision_function(Xt), ref.predict(krr._k(Xt)))
        preds = kernels.candidate_predictions(X, y, Xt, [{"kernel": kern, "gamma_mult": mult, "lam": 0.3}], "squared")
        assert (preds[0] == krr.predict(Xt)).all()
    # linear-kernel KLR is L2 logistic regression on X / sqrt(p) with C = 1 / (n * lam)
    klr = kernels.KernelLogisticClassifier(kernel="linear", lam=0.05).fit(X, y)
    lr = LogisticRegression(l1_ratio=0.0, C=1 / (60 * 0.05), tol=1e-10, max_iter=10000).fit(X / np.sqrt(40), y)
    assert np.allclose(klr.predict_proba(Xt), lr.predict_proba(Xt / np.sqrt(40)), atol=1e-4)


def test_extension_grids():
    from p1 import models
    assert len(models.candidates("svm_rbf_wide")) == 30 and len(models.candidates("svm_linear")) == 6
    assert [len(models.candidates(f"{f}_{k}")) for f in ("krr", "klr") for k in ("linear", "rbf", "laplacian", "auto")] == [7, 35, 35, 77] * 2
