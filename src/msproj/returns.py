"""Rendements et taux sans risque."""
from __future__ import annotations
import numpy as np
import pandas as pd


def compute_returns(prices: pd.DataFrame | pd.Series, kind: str = "log") -> pd.DataFrame | pd.Series:
    """Rendement logarithmique ln(P_t / P_{t-1}) ou simple P_t / P_{t-1} - 1.
    La première date n'a pas de rendement : elle est retirée."""
    if kind == "log":
        r = np.log(prices).diff()
    elif kind == "simple":
        r = prices.pct_change()
    else:
        raise ValueError("return_type doit être log | simple")
    return r.dropna(how="all")


def periods_per_year(cfg: dict) -> int:
    """Nombre de périodes par an utilisé pour annualiser (Sharpe, volatilité) et pour
    convertir le taux sans risque annuel en taux par période.
    - 'auto' : déduit de data.frequency grâce au tableau de la config (D, W, M) ;
    - un entier : valeur imposée par l'utilisateur (prioritaire)."""
    ev = cfg["evaluation"]
    ppy = ev["periods_per_year"]
    if ppy == "auto":
        table = ev["periods_per_year_by_frequency"]
        freq = cfg["data"]["frequency"]
        if freq not in table:
            raise ValueError(f"Fréquence '{freq}' absente de evaluation.periods_per_year_by_frequency")
        return int(table[freq])
    return int(ppy)


def risk_free_series(cfg: dict, index: pd.DatetimeIndex) -> pd.Series:
    """Taux sans risque par période : taux annuel divisé par le nombre de périodes par an."""
    rf = cfg["risk_free"]
    ppy = periods_per_year(cfg)
    if rf["source"] == "constant":
        return pd.Series(rf["annual_rate"] / ppy, index=index, name="rf")
    if rf["source"] == "csv":
        s = pd.read_csv(rf["csv_path"], index_col=0, parse_dates=True).iloc[:, 0]
        return (s.reindex(index).ffill() / 100 / ppy).rename("rf")
    raise ValueError("risk_free.source doit être constant | csv")