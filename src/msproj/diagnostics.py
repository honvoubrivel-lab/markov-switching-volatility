"""Statistiques descriptives et test de stationnarité (J7)."""
from __future__ import annotations
import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller
from .returns import periods_per_year


def descriptive_stats(ret: pd.Series, cfg: dict) -> pd.Series:
    """Moyenne et volatilité annualisées, asymétrie (skewness), kurtosis en excès, extrêmes."""
    ppy = periods_per_year(cfg)
    return pd.Series({
        "n_obs": int(len(ret)),
        "debut": str(ret.index[0].date()),
        "fin": str(ret.index[-1].date()),
        "moyenne_annualisee": ret.mean() * ppy,
        "volatilite_annualisee": ret.std(ddof=1) * np.sqrt(ppy),
        "skewness": ret.skew(),
        "kurtosis_exces": ret.kurt(),          # 0 pour une loi normale ; >0 = queues épaisses
        "min": ret.min(),
        "max": ret.max(),
    })


def adf_test(ret: pd.Series, cfg: dict) -> dict:
    """Test de Dickey-Fuller augmenté. H0 : la série a une racine unitaire (non stationnaire).
    p-value < seuil => on rejette H0 => la série est stationnaire."""
    dg = cfg["diagnostics"]
    # result_object=False : on garde le format "tuple" ; l'option évite le FutureWarning de statsmodels
    stat, pval, lag, nobs, crit, _ = adfuller(ret.dropna(), regression=dg["adf_regression"],
                                              autolag=dg["adf_autolag"], result_object=False)
    return {"statistique": float(stat), "p_value": float(pval), "retards_utilises": int(lag),
            "n_obs": int(nobs), "valeurs_critiques": {k: float(v) for k, v in crit.items()},
            "seuil": dg["significance"], "stationnaire": bool(pval < dg["significance"])}