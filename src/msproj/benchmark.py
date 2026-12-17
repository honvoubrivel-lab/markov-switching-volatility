"""Règle naïve de volatilité roulante (ratio court/long) -- paramètres lus dans la config."""
from __future__ import annotations
import pandas as pd


def naive_vol_signal(returns: pd.Series, cfg: dict) -> pd.Series:
    """Renvoie 1 si on est 'en stress' (ratio vol_courte/vol_longue > seuil), 0 sinon.
    Utilise uniquement l'information jusqu'à t (rolling standard) : aucune donnée future.
    Les long_window - 1 premières dates n'ont pas de signal (NaN) : il faut assez d'historique."""
    b = cfg["benchmark_naive"]
    ratio = returns.rolling(b["short_window"]).std() / returns.rolling(b["long_window"]).std()
    sig = (ratio > b["ratio_threshold"]).astype(float)
    sig[ratio.isna()] = float("nan")
    return sig.rename("naive_stress")