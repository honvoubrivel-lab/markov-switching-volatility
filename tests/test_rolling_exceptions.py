"""Amendement A2 : un plantage de l'estimation déclenche les graines de secours."""
import numpy as np
import pandas as pd
import pytest
from msproj import rolling


class _Fit:
    def __init__(self, converged, loglik):
        self.converged, self.loglik = converged, loglik


def test_plantage_puis_succes(monkeypatch):
    appels = []

    def faux(y, m, seed=None):
        appels.append(seed)
        if len(appels) == 1:
            raise np.linalg.LinAlgError("SVD did not converge")
        return _Fit(True, 10.0)

    monkeypatch.setattr(rolling, "fit_regime_model", faux)
    f, info = rolling._estimer_robuste(pd.Series([0.0]), {"maxiter": 10}, 5, 4)
    assert appels == [5, 6] and info["converged"] and info["attempts"] == 2 and info["seed_used"] == 6


def test_plantage_partout(monkeypatch):
    def faux(y, m, seed=None):
        raise np.linalg.LinAlgError("SVD did not converge")

    monkeypatch.setattr(rolling, "fit_regime_model", faux)
    with pytest.raises(np.linalg.LinAlgError):
        rolling._estimer_robuste(pd.Series([0.0]), {"maxiter": 10}, 5, 2)


def test_sans_plantage_comportement_inchange(monkeypatch):
    monkeypatch.setattr(rolling, "fit_regime_model", lambda y, m, seed=None: _Fit(True, 1.0))
    f, info = rolling._estimer_robuste(pd.Series([0.0]), {"maxiter": 10}, 5, 4)
    assert info["attempts"] == 1 and info["seed_used"] == 5