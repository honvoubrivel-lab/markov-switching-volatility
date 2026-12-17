"""Tests du nettoyage, des statistiques descriptives, du test ADF et des graphiques."""
import numpy as np
import pandas as pd
import pytest
from msproj.config import load_config
from msproj.data import clean_prices
from msproj.diagnostics import descriptive_stats, adf_test
from msproj.plots import plot_prices, plot_returns


def cfg(extra=()):
    return load_config("config.yaml", ["data.trading_asset=SPX", "data.tickers=['SPX','VIX']"] + list(extra))


def test_nettoyage_calendrier_et_report_limite():
    idx = pd.bdate_range("2020-01-01", periods=8)
    px = pd.DataFrame({"SPX": [1, 2, np.nan, 4, 5, 6, 7, 8.0],            # jour 3 : pas de cotation SPX
                       "VIX": [10, np.nan, 12, np.nan, np.nan, np.nan, np.nan, 18.0]}, index=idx)
    out, rep = clean_prices(px, cfg(["data.max_ffill=2"]))
    assert idx[2] not in out.index                       # la date sans cotation de l'actif est retirée
    assert rep["lignes_sans_actif_de_trading"] == 1
    assert out.loc[idx[1], "VIX"] == 10                  # trou de 1 jour comblé par la dernière valeur connue
    assert idx[6] not in out.index and idx[5] not in out.index  # trou trop long (>2) : lignes supprimées


def test_report_vers_l_avant_seulement():
    """Le report n'utilise que le passé : un trou initial ne doit jamais être comblé par une valeur future."""
    idx = pd.bdate_range("2020-01-01", periods=4)
    px = pd.DataFrame({"SPX": [1, 2, 3, 4.0], "VIX": [np.nan, 11, 12, 13.0]}, index=idx)
    out, _ = clean_prices(px, cfg())
    assert idx[0] not in out.index


def test_statistiques_descriptives_valeurs():
    r = pd.Series(np.random.default_rng(0).normal(0.001, 0.01, 2000), index=pd.bdate_range("2010-01-01", periods=2000))
    s = descriptive_stats(r, cfg())
    assert s["volatilite_annualisee"] == pytest.approx(r.std() * np.sqrt(252))
    assert s["moyenne_annualisee"] == pytest.approx(r.mean() * 252)
    assert abs(s["kurtosis_exces"]) < 0.5 and abs(s["skewness"]) < 0.3     # bruit gaussien


def test_adf_stationnaire_vs_marche_aleatoire():
    rng = np.random.default_rng(1)
    bruit = pd.Series(rng.normal(size=1500))
    marche = pd.Series(np.cumsum(rng.normal(size=1500)))
    assert adf_test(bruit, cfg())["stationnaire"] is True
    assert adf_test(marche, cfg())["stationnaire"] is False


def test_seuil_adf_lu_dans_la_config():
    bruit = pd.Series(np.random.default_rng(2).normal(size=1000))
    assert adf_test(bruit, cfg(["diagnostics.significance=0.01"]))["seuil"] == 0.01


def test_graphiques_crees(tmp_path):
    idx = pd.bdate_range("2020-01-01", periods=50)
    px = pd.DataFrame({"SPX": np.linspace(100, 120, 50), "VIX": np.linspace(20, 15, 50)}, index=idx)
    p1 = plot_prices(px, cfg(), tmp_path / "p.png")
    p2 = plot_returns(px["SPX"].pct_change().dropna().rename("SPX"), cfg(), tmp_path / "r.png")
    assert p1.exists() and p1.stat().st_size > 1000 and p2.exists() and p2.stat().st_size > 1000



def test_figure_regimes_creee(tmp_path):
    """Figure des régimes pour K = 2 et K = 3 (données artificielles)."""
    from msproj.plots import plot_regimes
    idx = pd.bdate_range("2020-01-01", periods=300)
    prix = pd.Series(100 * np.exp(np.cumsum(np.random.default_rng(0).normal(0, 0.01, 300))), index=idx, name="SPX")
    for k in (2, 3):
        brut = np.abs(np.random.default_rng(k).normal(size=(300, k))) ** 3
        lisse = pd.DataFrame(brut / brut.sum(axis=1, keepdims=True), index=idx, columns=[f"regime_{i}" for i in range(k)])
        tab = pd.DataFrame({"regime": ["calme", "intermediaire", "stress"][:k - 1] + ["stress"] if k == 3 else ["calme", "stress"],
                            "volatilite_annualisee": np.linspace(0.1, 0.4, k), "poids_long_terme": np.ones(k) / k},
                           index=lisse.columns)
        f = plot_regimes(prix, lisse, lisse["regime_%d" % (k - 1)].shift(3).bfill(), tab, cfg(), tmp_path / f"r{k}.png")
        assert f.exists() and f.stat().st_size > 1000