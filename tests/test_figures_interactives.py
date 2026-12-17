"""Figure interactive (fichier HTML) et mémoire des figures déjà faites."""
import numpy as np
import pandas as pd
import pytest
from msproj.cache_figures import a_jour, empreinte, memoriser
from msproj.config import load_config
from msproj.evaluation import evaluer

def _cfg(overrides):
    """Charge la config puis fige le taux sans risque (constant 2 %) : les tests ne dépendent pas de ton réglage."""
    cfg = load_config("config.yaml", overrides)
    cfg["risk_free"] = {"source": "constant", "annual_rate": 0.02, "csv_path": None}
    return cfg

def _donnees():
    cfg = _cfg(["data.source=synthetic", "model.k_regimes=3", "evaluation.oos_start=null", "evaluation.oos_end=null"])  
    idx = pd.bdate_range("2015-01-01", periods=500)
    ret = pd.Series(np.random.default_rng(3).normal(0.0003, 0.01, 500), index=idx)
    ps = np.random.default_rng(4).random(300)
    reg = pd.DataFrame({"rang_0": (1 - ps) * 0.7, "rang_1": (1 - ps) * 0.3, "rang_2": ps}, index=idx[200:])
    return cfg, evaluer(ret, reg, cfg)


def test_html_interactif_cree_avec_zoom_et_rebasage(tmp_path):
    pytest.importorskip("plotly")
    from msproj.plots_interactifs import plot_performance_interactif
    cfg, r = _donnees()
    f = plot_performance_interactif(r["net"], r["exposure"], cfg, tmp_path / "f.html")
    html = f.read_text(encoding="utf-8")
    assert f.stat().st_size > 100_000                     # plotly.js est inclus : la page marche sans internet
    assert "Rebaser sur la fenêtre visible" in html and "scrollZoom" in html
    assert "Markov-switching" in html and "Buy and hold" in html


def test_empreinte_change_si_les_donnees_ou_les_parametres_changent():
    d = pd.DataFrame({"a": [1.0, 2.0, 3.0]})
    e = empreinte(d, {"seuil": 0.5})
    assert e == empreinte(d.copy(), {"seuil": 0.5})
    assert e != empreinte(d, {"seuil": 0.7})
    assert e != empreinte(d.assign(a=[1.0, 2.0, 3.1]), {"seuil": 0.5})


def test_figure_a_jour_seulement_si_fichier_et_empreinte_identiques(tmp_path):
    f = tmp_path / "fig.png"
    assert not a_jour(f, "abc")                           # pas de fichier
    f.write_bytes(b"x")
    assert not a_jour(f, "abc")                           # fichier mais jamais mémorisé
    memoriser(f, "abc")
    assert a_jour(f, "abc") and not a_jour(f, "autre")    # mêmes données -> à jour ; autres paramètres -> à refaire