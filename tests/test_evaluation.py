"""Évaluation des 3 stratégies sur des signaux fabriqués à la main (aucune estimation, aucune donnée de marché)."""
import numpy as np
import pandas as pd
import pytest
from msproj.config import load_config
from msproj.evaluation import evaluer, CLES
from msproj.plots import plot_performance

def _cfg(overrides):
    """Charge la config puis fige le taux sans risque (constant 2 %) : les tests ne dépendent pas de ton réglage."""
    cfg = load_config("config.yaml", overrides)
    cfg["risk_free"] = {"source": "constant", "annual_rate": 0.02, "csv_path": None}
    return cfg

@pytest.fixture
def donnees():
    cfg = _cfg(["data.source=synthetic", "model.k_regimes=3", "evaluation.oos_start=null",
                "evaluation.oos_end=null", "strategy.exit_rule=stress_only"])
    idx = pd.bdate_range("2015-01-01", periods=600)
    ret = pd.Series(np.random.default_rng(3).normal(0.0003, 0.01, 600), index=idx, name="X")
    return cfg, ret, idx

def _regimes(idx, p_stress, p_calme=None):
    """Probabilités fabriquées : p_stress fixé ; le reste réparti entre calme et intermédiaire."""
    p_stress = np.asarray(p_stress, dtype=float)
    p_calme = (1 - p_stress) * 0.7 if p_calme is None else np.asarray(p_calme, dtype=float)
    return pd.DataFrame({"rang_0": p_calme, "rang_1": 1 - p_calme - p_stress, "rang_2": p_stress}, index=idx)


def test_memes_dates_pour_les_trois_strategies(donnees):
    cfg, ret, idx = donnees
    r = evaluer(ret, _regimes(idx[300:], np.zeros(300)), cfg)
    assert list(r["net"].columns) == list(CLES)
    assert r["net"].notna().all().all() and r["net"].index.equals(r["exposure"].index)
    assert r["periode"][0] == idx[301]                        # 1er signal en idx[300], appliqué le lendemain (délai 1)


def test_modele_toujours_investi_egal_buy_and_hold(donnees):
    cfg, ret, idx = donnees
    r = evaluer(ret, _regimes(idx[300:], np.zeros(300)), cfg)
    pd.testing.assert_series_equal(r["net"]["markov"], r["net"]["buy_hold"], check_names=False)
    assert r["table"].iloc[0]["hors_marche_pct"] == 0.0 and r["table"].iloc[0]["changements_par_an"] == 0.0


def test_modele_toujours_en_liquidites_rapporte_le_sans_risque(donnees):
    cfg, ret, idx = donnees
    r = evaluer(ret, _regimes(idx[300:], np.ones(300), p_calme=np.zeros(300)), cfg)
    taux_jour = cfg["risk_free"]["annual_rate"] / 252
    assert r["net"]["markov"].iloc[1:].eq(taux_jour).all() or np.allclose(r["net"]["markov"].iloc[1:], taux_jour)
    assert r["table"].iloc[0]["hors_marche_pct"] == 1.0
    assert abs(r["table"].iloc[0]["ann_vol"]) < 1e-12


def test_regle_non_calme_sort_plus_que_regle_crise(donnees):
    cfg, ret, idx = donnees
    ps = np.full(300, 0.1); pc = np.full(300, 0.3)             # intermédiaire dominant : 0,6 ; stress 0,1 ; calme 0,3
    a = evaluer(ret, _regimes(idx[300:], ps, pc), cfg)
    cfg_b = _cfg(["data.source=synthetic", "model.k_regimes=3", "evaluation.oos_start=null",
                  "evaluation.oos_end=null", "strategy.exit_rule=not_calm"])
    b = evaluer(ret, _regimes(idx[300:], ps, pc), cfg_b)
    assert a["table"].iloc[0]["hors_marche_pct"] == 0.0         # stress_only : P(stress)=0,1 < 0,5 -> toujours investi
    assert b["table"].iloc[0]["hors_marche_pct"] == 1.0         # not_calm : 1 - 0,3 = 0,7 > 0,5 -> toujours dehors


def test_fenetre_oos_de_la_config_respectee(donnees):
    cfg, ret, idx = donnees
    c = _cfg(["data.source=synthetic", "model.k_regimes=3",
              f"evaluation.oos_start={idx[400].date()}", f"evaluation.oos_end={idx[500].date()}"])
    r = evaluer(ret, _regimes(idx[300:], np.zeros(300)), c)
    assert r["periode"] == (idx[400], idx[500])


def test_cout_visible_quand_on_change_de_position(donnees):
    cfg, ret, idx = donnees
    ps = np.zeros(300); ps[100:150] = 0.9                      # 50 jours de stress au milieu
    r = evaluer(ret, _regimes(idx[300:], ps), cfg)
    t = r["table"].iloc[0]
    assert t["changements_par_an"] > 0 and t["cout_annuel"] > 0
    assert t["sharpe_brut"] != t["sharpe"]


def test_modele_ne_voit_pas_le_futur(donnees):
    """Modifier les probabilités APRÈS la date T ne change pas les rendements de la stratégie jusqu'à T."""
    cfg, ret, idx = donnees
    ps = np.random.default_rng(1).random(300)
    reg = _regimes(idx[300:], ps)
    T = idx[400]
    ref = evaluer(ret, reg, cfg)["net"]["markov"].loc[:T]
    reg2 = reg.copy(); reg2.loc[reg2.index > T] = reg2.loc[reg2.index > T].iloc[::-1].values
    mod = evaluer(ret, reg2, cfg)["net"]["markov"].loc[:T]
    pd.testing.assert_series_equal(ref, mod)


def test_figure_performance_creee(donnees, tmp_path):
    cfg, ret, idx = donnees
    r = evaluer(ret, _regimes(idx[300:], np.random.default_rng(2).random(300)), cfg)
    f = plot_performance(r["net"], r["exposure"], r["table"], cfg, tmp_path / "f.png", partiel=True)
    assert f.exists() and f.stat().st_size > 1000