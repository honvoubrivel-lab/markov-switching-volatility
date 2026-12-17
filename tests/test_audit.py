"""Tests des outils d'audit : séries synthétiques dont on connaît la réponse."""
import pandas as pd
from msproj.audit import datation_drawdown, episodes


def test_datation_drawdown():
    idx = pd.bdate_range("2020-01-01", periods=6)
    net = pd.Series([0.10, -0.20, -0.10, 0.0, 0.50, 0.10], index=idx)
    r = datation_drawdown(net)
    assert r["date_pic"] == idx[0]
    assert r["date_creux"] == idx[2]
    assert r["date_recuperation"] == idx[4]
    assert abs(r["max_drawdown"] - (0.792 / 1.1 - 1)) < 1e-12
    assert r["jours_pic_creux"] == 2
    assert r["jours_creux_recup"] == 2


def test_drawdown_depuis_le_depart():
    idx = pd.bdate_range("2020-01-01", periods=3)
    r = datation_drawdown(pd.Series([-0.1, -0.1, 0.05], index=idx))
    assert r["date_pic"] is None and r["date_creux"] == idx[1] and r["date_recuperation"] is None
    assert r["jours_pic_creux"] == 2


def test_episodes():
    m = pd.Series([False, True, True, False, True, False])
    e = episodes(m)
    assert e["n"] == 2 and e["moyenne"] == 1.5 and e["max"] == 2 and e["courts_5j"] == 2
    assert episodes(pd.Series([False, False]))["n"] == 0