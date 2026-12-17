"""Métriques de performance (J23-J25). Le test statistique (Diebold-Mariano / bootstrap par blocs) viendra en J30-J33.

CONVENTION : tous les rendements passés à ces fonctions sont des rendements SIMPLES (arithmétiques) par période.
Un rendement simple se compose par produit (richesse = produit des (1+r)), ce qui est exact pour un portefeuille
qui combine actif risqué et liquidités. Les rendements logarithmiques de l'actif sont donc convertis (expm1)
avant de calculer la stratégie."""
from __future__ import annotations
import numpy as np
import pandas as pd


def wealth_index(ret: pd.Series, base: float = 1.0) -> pd.Series:
    """Valeur cumulée d'un investissement de `base` : base * produit(1 + r)."""
    return base * (1.0 + ret).cumprod()


def drawdown_series(ret: pd.Series) -> pd.Series:
    """Perte (en %, <= 0) par rapport au plus haut atteint jusque-là."""
    w = wealth_index(ret)
    return w / w.cummax() - 1.0


def performance_summary(ret: pd.Series, rf: pd.Series, periods_per_year: int) -> dict:
    """Résumé de performance annualisé.
      ann_return_geo : rendement annuel géométrique (croissance réelle du capital)
      ann_return     : moyenne arithmétique des rendements x périodes par an
      ann_vol        : écart-type des rendements x racine(périodes par an)
      sharpe         : moyenne des rendements EN EXCÈS du sans-risque / écart-type de ces excès, x racine(périodes par an)
      max_drawdown   : pire chute depuis un plus haut (négatif)"""
    ret = ret.dropna()
    if len(ret) < 2:
        raise ValueError("Au moins 2 rendements sont nécessaires")
    ex = ret - rf.reindex(ret.index)
    sd_ex = ex.std(ddof=1)
    sd = ret.std(ddof=1)
    annees = len(ret) / periods_per_year
    return {
        "ann_return": float(ret.mean() * periods_per_year),
        "ann_return_geo": float(wealth_index(ret).iloc[-1] ** (1.0 / annees) - 1.0),
        "ann_vol": float(sd * np.sqrt(periods_per_year)),
        "sharpe": float(ex.mean() / sd_ex * np.sqrt(periods_per_year)) if sd_ex > 1e-12 else float("nan"),
        "max_drawdown": float(drawdown_series(ret).min()),
        "n_obs": int(len(ret)),
    }


def sharpe_difference_test(*args, **kwargs):
    raise NotImplementedError("Test Diebold-Mariano / block bootstrap : à implémenter (J30-J33)")