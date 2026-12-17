"""Règle naïve de volatilité roulante : tests sur séries fabriquées."""
import numpy as np
import pandas as pd
import pytest
from msproj.benchmark import naive_vol_signal

CFG = {"benchmark_naive": {"short_window": 5, "long_window": 20, "ratio_threshold": 1.0}}


def _serie(n=60, choc_a=40):
    rng = np.random.default_rng(1)
    r = rng.normal(0, 0.005, n)
    r[choc_a:] = rng.normal(0, 0.03, n - choc_a)             # la volatilité explose à partir de choc_a
    return pd.Series(r, index=pd.bdate_range("2020-01-01", periods=n))


def test_demarrage_sans_signal_puis_signal_binaire():
    s = naive_vol_signal(_serie(), CFG)
    assert s.iloc[:19].isna().all() and s.iloc[19:].notna().all()    # il faut long_window observations
    assert set(s.dropna().unique()) <= {0.0, 1.0}


def test_detecte_la_hausse_de_volatilite():
    s = naive_vol_signal(_serie(), CFG)
    assert s.iloc[45:].mean() > 0.8                                  # après le choc, la vol courte dépasse la vol longue
    assert s.iloc[20:38].mean() < s.iloc[45:].mean() - 0.2          # nettement moins de signaux en période calme


def test_aucune_information_du_futur():
    r = _serie()
    ref = naive_vol_signal(r.iloc[:50], CFG)
    r2 = r.copy(); r2.iloc[50:] *= 10
    mod = naive_vol_signal(r2, CFG).loc[ref.index]
    pd.testing.assert_series_equal(ref, mod)


def test_seuil_et_fenetres_viennent_de_la_config():
    r = _serie()
    haut = naive_vol_signal(r, {"benchmark_naive": {**CFG["benchmark_naive"], "ratio_threshold": 100.0}})
    assert haut.dropna().sum() == 0                                  # seuil énorme : jamais de stress