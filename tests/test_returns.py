"""Tests de l'annualisation automatique selon la fréquence des données."""
import pandas as pd
import pytest
from msproj.config import load_config
from msproj.returns import periods_per_year, risk_free_series


def test_auto_suit_la_frequence():
    assert periods_per_year(load_config("config.yaml", ["data.frequency=D"])) == 252
    assert periods_per_year(load_config("config.yaml", ["data.frequency=W"])) == 52
    assert periods_per_year(load_config("config.yaml", ["data.frequency=M"])) == 12


def test_valeur_imposee_prioritaire():
    c = load_config("config.yaml", ["data.frequency=W", "evaluation.periods_per_year=250"])
    assert periods_per_year(c) == 250


def test_taux_sans_risque_change_avec_la_frequence():
    idx = pd.bdate_range("2020-01-01", periods=3)
    j = risk_free_series(load_config("config.yaml", ["risk_free.source=constant", "risk_free.annual_rate=0.052", "data.frequency=D"]), idx)
    h = risk_free_series(load_config("config.yaml", ["risk_free.source=constant", "risk_free.annual_rate=0.052", "data.frequency=W"]), idx)
    assert j.iloc[0] == pytest.approx(0.052 / 252) and h.iloc[0] == pytest.approx(0.052 / 52)



def test_taux_sans_risque_csv_converti_par_periode(tmp_path):
    """CSV en % annuel -> taux par jour (divisé par 100 puis par 252), jours manquants reportés (ffill)."""
    import pandas as pd
    from msproj.config import load_config
    from msproj.returns import risk_free_series
    f = tmp_path / "rf.csv"
    pd.DataFrame({"x": [5.0, 2.52]}, index=pd.to_datetime(["2020-01-01", "2020-01-03"])).to_csv(f)
    cfg = load_config("config.yaml", ["risk_free.source=csv", f"risk_free.csv_path={f}"])
    rf = risk_free_series(cfg, pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-03"]))
    assert rf.tolist() == pytest.approx([0.05 / 252, 0.05 / 252, 0.0252 / 252])