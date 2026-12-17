"""Tests du chargeur de configuration (aucun calcul lourd, aucune donnée)."""
import pytest
from msproj.config import load_config


def test_chargement_par_defaut():
    cfg = load_config("config.yaml")
    assert cfg["model"]["k_regimes"] >= 2          # la valeur gelée du projet (3) peut changer : on teste la validité
    assert cfg["rolling"]["window_length"] == 2000

def test_surcharge_dates_en_texte():
    cfg = load_config("config.yaml", ["data.start=1995-06-01", "data.end=2010-12-31"])
    assert cfg["data"]["start"] == "1995-06-01"     # texte, pas un objet date
    assert cfg["data"]["end"] == "2010-12-31"


def test_surcharge_nombre_et_liste():
    cfg = load_config("config.yaml", ["model.k_regimes=3", "strategy.threshold_grid=[0.2,0.8]"])
    assert cfg["model"]["k_regimes"] == 3
    assert cfg["strategy"]["threshold_grid"] == [0.2, 0.8]


def test_cle_inconnue_refusee():
    with pytest.raises(KeyError):
        load_config("config.yaml", ["data.inexistant=1"])


def test_delai_zero_refuse():
    with pytest.raises(ValueError):
        load_config("config.yaml", ["strategy.delay=0"])


def test_fenetre_trop_petite_refusee():
    with pytest.raises(ValueError):
        load_config("config.yaml", ["rolling.window_length=100"])