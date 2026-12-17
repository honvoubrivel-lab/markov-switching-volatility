"""Tests du modèle de régimes sur données simulées dont les vrais régimes sont connus."""
import numpy as np
import pandas as pd
import pytest
from msproj.config import load_config
from msproj.data import load_prices
from msproj.returns import compute_returns
from msproj.model import fit_regime_model, filtered_stress_with_params

ARGS = ["data.source=synthetic", "data.synthetic.n_obs=1200", "model.search_reps=3"]


@pytest.fixture(scope="module")
def ajuste():
    cfg = load_config("config.yaml", ARGS)
    px = load_prices(cfg)
    r = compute_returns(px.iloc[:, 0], "log")
    vrai = px.attrs["true_states"].reindex(r.index)       # 0 = calme, 1 = stress (vérité de la simulation)
    return cfg, r, vrai, fit_regime_model(r, cfg["model"], seed=1)


def test_probabilites_valides(ajuste):
    _, _, _, fr = ajuste
    p = fr.filtered[[c for c in fr.filtered.columns if c.startswith("regime_")]]
    assert ((p >= 0) & (p <= 1)).all().all()
    assert np.allclose(p.sum(axis=1), 1.0)                 # les K probabilités somment à 1 à chaque date


def test_matrice_de_transition_colonnes_somment_a_un(ajuste):
    _, _, _, fr = ajuste
    assert np.allclose(fr.transition.sum(axis=0), 1.0)     # convention P[i, j] = P(S_t=i | S_{t-1}=j)


def test_regime_stress_est_celui_de_plus_forte_variance(ajuste):
    _, _, _, fr = ajuste
    var = [fr.params[f"sigma2[{i}]"] for i in range(2)]
    assert var[fr.stress_index] == max(var)


def test_le_modele_retrouve_les_vrais_regimes(ajuste):
    _, _, vrai, fr = ajuste
    corr = np.corrcoef(fr.filtered["stress"], (vrai == 1).astype(float))[0, 1]
    assert corr > 0.6                                       # la simulation donne ~0.84 ; seuil prudent


def test_filtre_sans_information_du_futur(ajuste):
    """P(stress en t) calculée avec seulement y_1..y_t = valeur du filtre complet au même point."""
    cfg, r, _, fr = ajuste
    t = 800
    p = filtered_stress_with_params(r.iloc[: t + 1], cfg["model"], fr.params, fr.stress_index)
    assert p == pytest.approx(fr.filtered["stress"].iloc[t], abs=1e-8)


def test_lisse_differe_du_filtre(ajuste):
    """Le lissé utilise le futur : il ne doit pas être identique au filtré."""
    _, _, _, fr = ajuste
    assert not np.allclose(fr.filtered["stress"], fr.smoothed["stress"])


def test_k_regimes_3_fonctionne():
    cfg = load_config("config.yaml", ARGS + ["model.k_regimes=3", "model.search_reps=2"])
    r = compute_returns(load_prices(cfg).iloc[:, 0], "log")
    fr = fit_regime_model(r, cfg["model"], seed=1)
    assert fr.transition.shape == (3, 3)
    assert 0 <= fr.stress_index < 3



def test_estimation_reproductible():
    """Même données + même graine -> exactement les mêmes paramètres (indispensable pour comparer des runs)."""
    cfg = load_config("config.yaml", ARGS + ["data.synthetic.n_obs=500"])
    r = compute_returns(load_prices(cfg).iloc[:, 0], "log")
    a = fit_regime_model(r, cfg["model"], seed=7)
    b = fit_regime_model(r, cfg["model"], seed=7)
    assert np.allclose(a.params.values, b.params.values)





def test_moyenne_commune_si_switching_mean_faux():
    """switching_mean=false : une seule moyenne, seules les variances changent avec le régime."""
    cfg = load_config("config.yaml", ARGS + ["model.switching_mean=false", "model.search_reps=2"])
    r = compute_returns(load_prices(cfg).iloc[:, 0], "log")
    fr = fit_regime_model(r, cfg["model"], seed=1)
    assert fr.converged                                   # plus de non-convergence silencieuse
    assert "const" in fr.params.index and "const[0]" not in fr.params.index
    assert abs(fr.params["const"]) < 0.01                 # une moyenne quotidienne plausible (pas 1034)
    var = [fr.params[f"sigma2[{i}]"] for i in range(2)]
    assert var[fr.stress_index] == max(var)


def test_config_refuse_ni_moyenne_ni_variance():
    with pytest.raises(ValueError):
        load_config("config.yaml", ["model.switching_mean=false", "model.switching_variance=false"])




def test_modele_principal_converge(ajuste):
    _, _, _, fr = ajuste
    assert fr.converged and np.isfinite(fr.loglik)