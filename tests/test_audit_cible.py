"""Test de l'audit de l'extension : tous les contrôles passent sur le marché simulé, et une exposition décalée par erreur est détectée."""
import numpy as np
import pytest
from msproj.audit_cible import controles
from msproj.cible_vol import executer
from test_cible_vol import _cfg, _marche


@pytest.fixture(scope="module")
def sim():
    ret, regimes, params = _marche(seed=33)
    cfg = _cfg()
    return ret, regimes, params, cfg, executer(ret, regimes, params, cfg, bootstrap=False, sensibilites=False)


def test_audit_tous_les_controles_passent_sur_la_simulation(sim):
    ret, regimes, params, cfg, out = sim
    lignes = controles(ret, regimes, params, cfg, out)
    echecs = [(n, d) for n, ok, d in lignes if not ok]
    assert not echecs, echecs
    assert len(lignes) >= 15


def test_audit_detecte_une_exposition_decalee(sim):
    ret, regimes, params, cfg, out = sim
    faux = dict(out)
    e = out["expositions"].copy()
    e["markov_cible"] = e["markov_cible"].shift(1).bfill()             # exposition retardée d'un jour par erreur
    faux["expositions"] = e
    echecs = [n for n, ok, _ in controles(ret, regimes, params, cfg, faux) if not ok]
    assert any("décidée au jour de bourse précédent" in n for n in echecs)


def test_audit_detecte_une_prevision_corrompue(sim):
    ret, regimes, params, cfg, out = sim
    faux = dict(out)
    p = out["previsions"].copy()
    p.iloc[100, p.columns.get_loc("markov")] *= 1.01                    # une seule prévision modifiée de 1 %
    faux["previsions"] = p
    echecs = [n for n, ok, _ in controles(ret, regimes, params, cfg, faux) if not ok]
    assert any("Prévision Markov" in n for n in echecs)


def test_audit_detecte_des_metriques_incorrectes(sim):
    ret, regimes, params, cfg, out = sim
    faux = dict(out)
    t = out["table"].copy()
    t.loc["markov_cible", "sharpe"] += 0.01
    faux["table"] = t
    assert any("Sharpe" in n for n, ok, _ in controles(ret, regimes, params, cfg, faux) if not ok)