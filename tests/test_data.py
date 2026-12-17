"""Tests des données et des rendements. Aucun accès réseau : données simulées ou CSV temporaire."""
import numpy as np
import pandas as pd
import pytest
from msproj.config import load_config
from msproj.data import load_prices
from msproj.returns import compute_returns, risk_free_series

SYNTH = ["data.source=synthetic", "data.synthetic.n_obs=1000", "data.start=2005-01-03"]


def cfg(extra=()):
    return load_config("config.yaml", SYNTH + list(extra))


def test_synthetic_reproductible():
    a, b = load_prices(cfg()), load_prices(cfg())
    pd.testing.assert_frame_equal(a, b)                       # même graine -> mêmes données


def test_synthetic_change_si_graine_change():
    a = load_prices(cfg())
    b = load_prices(cfg(["project.seed=999"]))
    assert not a.equals(b)


def test_dates_suivent_la_config():
    px = load_prices(cfg(["data.start=2006-01-02", "data.end=2007-06-30"]))
    assert px.index[0] >= pd.Timestamp("2006-01-02")
    assert px.index[-1] <= pd.Timestamp("2007-06-30")


def test_frequence_hebdomadaire_et_mensuelle():
    d = len(load_prices(cfg()))
    w = len(load_prices(cfg(["data.frequency=W"])))
    m = len(load_prices(cfg(["data.frequency=M"])))
    assert m < w < d


def test_source_csv(tmp_path):
    idx = pd.bdate_range("2010-01-04", periods=50)
    f = tmp_path / "p.csv"
    pd.DataFrame({"^GSPC": np.linspace(100, 110, 50)}, index=idx).rename_axis("Date").to_csv(f)
    c = load_config("config.yaml", ["data.source=csv", f"data.csv_path={f.as_posix()}",
                                    "data.start=2010-01-04", "data.tickers=['^GSPC']"])
    px = load_prices(c)
    assert len(px) == 50 and px.columns.tolist() == ["^GSPC"]


def test_rendement_log_valeur_exacte():
    px = pd.Series([100.0, 110.0, 99.0], index=pd.bdate_range("2020-01-01", periods=3))
    r = compute_returns(px, "log")
    assert len(r) == 2                                         # la 1re date (NaN) est retirée
    assert r.iloc[0] == pytest.approx(np.log(1.1))
    assert r.iloc[1] == pytest.approx(np.log(0.9))


def test_rendement_simple_valeur_exacte():
    px = pd.Series([100.0, 110.0, 99.0], index=pd.bdate_range("2020-01-01", periods=3))
    r = compute_returns(px, "simple")
    assert r.iloc[0] == pytest.approx(0.10) and r.iloc[1] == pytest.approx(-0.10)


def test_type_de_rendement_invalide():
    with pytest.raises(ValueError):
        compute_returns(pd.Series([1.0, 2.0]), "autre")


def test_taux_sans_risque_constant():
    c = cfg(["risk_free.source=constant", "risk_free.annual_rate=0.0252"])
    idx = pd.bdate_range("2020-01-01", periods=5)
    rf = risk_free_series(c, idx)
    assert rf.iloc[0] == pytest.approx(0.0252 / 252)