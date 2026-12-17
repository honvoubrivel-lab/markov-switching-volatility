"""Tests des outils d'inférence : cas dont on connaît la réponse."""
import numpy as np
from msproj.inference import indices_blocs, dm_hac, bootstrap_difference


def test_indices_blocs():
    idx = indices_blocs(103, 20, 7, np.random.default_rng(1))
    assert idx.shape == (7, 103) and idx.min() >= 0 and idx.max() < 103
    assert ((idx[:, 1:20] - idx[:, :19]) % 103 == 1).all()       # dans un bloc, les jours se suivent


def test_dm_sans_retard_egal_t_classique():
    d = np.random.default_rng(2).normal(0.001, 0.01, 500)
    z = d.mean() / (d.std(ddof=0) / np.sqrt(500))
    assert abs(dm_hac(d, lags=0)["z"] - z) < 1e-10


def test_dm_detecte_une_vraie_difference():
    d = np.random.default_rng(3).normal(0.01, 0.01, 500)
    assert dm_hac(d)["p"] < 1e-6


def test_dm_pas_de_difference():
    d = np.random.default_rng(4).normal(0.0, 0.01, 500)
    assert abs(dm_hac(d)["z"]) < 4


def test_bootstrap_series_identiques():
    x = np.random.default_rng(5).normal(0.0004, 0.01, 800)
    r = bootstrap_difference(x, x, np.zeros(800), 252, 10, 200, seed=1)
    assert r["sharpe"]["obs"] == 0 and r["sharpe"]["p"] == 1.0


def test_bootstrap_detecte_un_ecart_net():
    b = np.random.default_rng(6).normal(0.0, 0.01, 1500)
    r = bootstrap_difference(b + 0.004, b, np.zeros(1500), 252, 20, 200, seed=1)
    assert r["sharpe"]["ic_bas"] > 0 and r["sharpe"]["p"] < 0.02