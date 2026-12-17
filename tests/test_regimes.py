"""Tests du tableau des régimes et de l'estimation multi-graines (données simulées)."""
import numpy as np
import pandas as pd
import pytest
from msproj.config import load_config
from msproj.data import load_prices
from msproj.returns import compute_returns
from msproj.regimes import ergodic_probabilities, regime_table, multi_start
from msproj.model import fit_regime_model

ARGS = ["data.source=synthetic", "data.synthetic.n_obs=1200", "model.search_reps=3", "estimation.seeds=[1,2,3]"]


@pytest.fixture(scope="module")
def etat():
    cfg = load_config("config.yaml", ARGS)
    r = compute_returns(load_prices(cfg).iloc[:, 0], "log")
    return cfg, r


def test_probabilites_de_long_terme():
    P = np.array([[0.9, 0.2], [0.1, 0.8]])                  # colonnes somment à 1
    pi = ergodic_probabilities(P)
    assert pi.sum() == pytest.approx(1.0) and np.allclose(P @ pi, pi)
    assert pi == pytest.approx([2 / 3, 1 / 3])               # résultat analytique : (0.2, 0.1)/0.3


@pytest.mark.parametrize("k, attendu", [(2, {"calme", "stress"}), (3, {"calme", "intermediaire", "stress"})])
def test_tableau_des_regimes(etat, k, attendu):
    cfg, r = etat
    mcfg = {**cfg["model"], "k_regimes": k}                  # on impose K ici, indépendamment de config.yaml
    fr = fit_regime_model(r, mcfg, seed=1)
    t = regime_table(fr, {**cfg, "model": mcfg})
    assert set(t["regime"]) == attendu
    vol = t.set_index("regime")["volatilite_annualisee"]
    assert vol["stress"] == vol.max() and vol["calme"] == vol.min()      # stress = le plus volatil, calme = le moins volatil
    assert t["poids_long_terme"].sum() == pytest.approx(1.0)
    assert (t["duree_moyenne_periodes"] > 1).all()

def test_multi_start_choisit_la_meilleure_vraisemblance(etat):
    cfg, r = etat
    tab, best = multi_start(r, cfg)
    assert len(tab) == 3 and tab["converge"].all()
    assert best.loglik == pytest.approx(tab["loglik"].max())


def test_k3_etiquettes(etat):
    cfg, r = etat
    c = load_config("config.yaml", ARGS + ["model.k_regimes=3", "model.search_reps=2"])
    t = regime_table(fit_regime_model(r, c["model"], seed=1), c)
    assert sorted(t["regime"]) == ["calme", "intermediaire", "stress"]




def test_comparaison_specifications(etat):
    cfg, r = etat
    c = load_config("config.yaml", ARGS + ["comparison.seeds=[1,2]", "model.search_reps=2"])
    c["comparison"]["specs"] = c["comparison"]["specs"][:2]               # K=2 et K=3 seulement (rapide)
    from msproj.regimes import compare_specs
    t = compare_specs(r, c)
    assert list(t.index) == ["K=2", "K=3"]
    assert t["meilleur_BIC"].sum() == 1 and t["meilleur_AIC"].sum() == 1
    # AIC = 2k - 2 logL : vérification de la formule
    assert t["AIC"].iloc[0] == pytest.approx(2 * t["n_parametres"].iloc[0] - 2 * t["loglik"].iloc[0], abs=1e-6)
    assert t["n_parametres"].iloc[1] > t["n_parametres"].iloc[0]           # K=3 a plus de paramètres