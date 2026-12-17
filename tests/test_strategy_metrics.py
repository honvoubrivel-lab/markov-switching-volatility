"""Exposition, délai, coûts, métriques : tests sur des cas calculables à la main (aucune donnée de marché)."""
import numpy as np
import pandas as pd
import pytest
from msproj.strategy import exposure_from_stress, strategy_returns
from msproj.metrics import wealth_index, drawdown_series, performance_summary

S = {"threshold": 0.5, "exposure_in": 1.0, "exposure_out": 0.0, "delay": 1, "transaction_cost_bp": 10}


def _idx(n):
    return pd.bdate_range("2020-01-01", periods=n)


def test_exposition_seuil_et_nan():
    p = pd.Series([0.1, 0.5, 0.51, np.nan], index=_idx(4))
    e = exposure_from_stress(p, S)
    assert e.iloc[:3].tolist() == [1.0, 1.0, 0.0]          # strictement supérieur au seuil => sortie
    assert np.isnan(e.iloc[3])                             # pas de signal => pas d'exposition décidée


def test_delai_la_decision_de_t_s_applique_a_t_plus_1():
    idx = _idx(5)
    expo = pd.Series([1.0, 1.0, 0.0, 0.0, 0.0], index=idx)     # décision de sortir prise le jour 2
    actif = pd.Series([0.01, 0.01, -0.10, -0.10, -0.10], index=idx)
    rf = pd.Series(0.0, index=idx)
    r = strategy_returns(actif, expo, rf, S)
    # exposition appliquée = décalée d'un jour : le jour 2 on est encore investi (perte -10 %), le jour 3 on est sorti
    assert r.loc[idx[2], "exposure"] == 1.0 and r.loc[idx[3], "exposure"] == 0.0
    assert r.loc[idx[2], "net"] == pytest.approx(-0.10, abs=1e-3)
    assert r.loc[idx[3], "net"] == pytest.approx(0.0, abs=1e-3)
    assert idx[0] not in r.index                               # 1er jour : aucune exposition décidée la veille


def test_couts_proportionnels_aux_changements_d_exposition():
    idx = _idx(4)
    expo = pd.Series([1.0, 0.0, 0.0, 1.0], index=idx)
    r = strategy_returns(pd.Series(0.0, index=idx), expo, pd.Series(0.0, index=idx), S)
    # exposition appliquée : [NaN, 1, 0, 0] -> changements : 0 (début), 1 (sortie), 0
    assert r["turnover"].tolist() == [0.0, 1.0, 0.0]
    assert r["net"].tolist() == pytest.approx([0.0, -0.0010, 0.0])      # 10 bp = 0,0010 lors de la sortie
    assert (r["gross"] - r["net"]).sum() == pytest.approx(0.0010)


def test_liquidites_rapportent_le_sans_risque():
    idx = _idx(3)
    expo = pd.Series(0.0, index=idx)
    r = strategy_returns(pd.Series(0.05, index=idx), expo, pd.Series(0.0001, index=idx), {**S, "transaction_cost_bp": 0})
    assert r["net"].tolist() == pytest.approx([0.0001, 0.0001])


def test_aucune_information_du_futur_dans_la_strategie():
    """Modifier les rendements futurs ne change pas les rendements de la stratégie jusqu'à T."""
    idx = _idx(20)
    rng = np.random.default_rng(0)
    actif = pd.Series(rng.normal(0, 0.01, 20), index=idx)
    expo = pd.Series((rng.random(20) > 0.5).astype(float), index=idx)
    rf = pd.Series(0.0001, index=idx)
    ref = strategy_returns(actif, expo, rf, S).loc[:idx[10]]
    actif2, expo2 = actif.copy(), expo.copy()
    actif2.iloc[11:] *= 10
    expo2.iloc[10:] = 1 - expo2.iloc[10:]          # même la décision prise en T=10 ne touche que le jour 11
    mod = strategy_returns(actif2, expo2, rf, S).loc[:idx[10]]
    pd.testing.assert_frame_equal(ref, mod)


def test_richesse_et_drawdown_calcul_a_la_main():
    r = pd.Series([0.10, -0.50, 0.20], index=_idx(3))
    w = wealth_index(r)
    assert w.tolist() == pytest.approx([1.10, 0.55, 0.66])
    assert drawdown_series(r).min() == pytest.approx(-0.50)       # 1,10 -> 0,55


def test_sharpe_formule_et_annualisation():
    idx = _idx(4)
    ret = pd.Series([0.02, 0.00, 0.02, 0.00], index=idx)
    rf = pd.Series(0.001, index=idx)
    p = performance_summary(ret, rf, periods_per_year=252)
    ex = ret - rf
    assert p["sharpe"] == pytest.approx(ex.mean() / ex.std(ddof=1) * np.sqrt(252))
    assert p["ann_vol"] == pytest.approx(ret.std(ddof=1) * np.sqrt(252))
    assert p["ann_return"] == pytest.approx(0.01 * 252)


def test_sharpe_utilise_l_ecart_type_des_exces_si_rf_variable():
    idx = _idx(6)
    ret = pd.Series([0.01, 0.02, -0.01, 0.00, 0.015, 0.005], index=idx)
    rf = pd.Series([0.0, 0.001, 0.002, 0.003, 0.004, 0.005], index=idx)
    p = performance_summary(ret, rf, 252)
    ex = ret - rf
    assert p["sharpe"] == pytest.approx(ex.mean() / ex.std(ddof=1) * np.sqrt(252))


def test_rendement_geometrique_un_an():
    ret = pd.Series(0.0004, index=_idx(252))
    p = performance_summary(ret, pd.Series(0.0, index=ret.index), 252)
    assert p["ann_return_geo"] == pytest.approx(1.0004 ** 252 - 1)
    assert np.isnan(p["sharpe"])                          # écart-type nul : Sharpe indéfini (NaN), pas d'erreur