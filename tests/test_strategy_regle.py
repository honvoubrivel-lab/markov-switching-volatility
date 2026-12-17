"""Règle de sortie (stress_only / not_calm) : tests sur probabilités fabriquées à la main."""
import pandas as pd
import pytest
from msproj.strategy import risk_off_probability


@pytest.fixture
def reg():
    # colonnes : rang_0 (calme), rang_1 (intermédiaire), rang_2 (stress)
    return pd.DataFrame({"rang_0": [0.8, 0.1, 0.0], "rang_1": [0.15, 0.4, 0.2], "rang_2": [0.05, 0.5, 0.8]},
                        index=pd.bdate_range("2020-01-01", periods=3))


def test_stress_only_prend_la_derniere_colonne(reg):
    p = risk_off_probability(reg, {"exit_rule": "stress_only"})
    assert p.tolist() == [0.05, 0.5, 0.8]


def test_not_calm_est_un_moins_proba_calme(reg):
    p = risk_off_probability(reg, {"exit_rule": "not_calm"})
    assert p.tolist() == pytest.approx([0.2, 0.9, 1.0])


def test_not_calm_sort_plus_souvent_que_stress_only(reg):
    a = risk_off_probability(reg, {"exit_rule": "stress_only"})
    b = risk_off_probability(reg, {"exit_rule": "not_calm"})
    assert (b >= a).all()


def test_regle_inconnue_refusee(reg):
    with pytest.raises(ValueError):
        risk_off_probability(reg, {"exit_rule": "n_importe_quoi"})