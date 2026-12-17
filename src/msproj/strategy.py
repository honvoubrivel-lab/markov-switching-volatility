"""Transformation signal -> exposition -> rendements de stratégie (coûts, délai)."""
from __future__ import annotations
import pandas as pd

REGLES_SORTIE = ("stress_only", "not_calm")


def risk_off_probability(regimes: pd.DataFrame, s: dict) -> pd.Series:
    """Probabilité « de sortir du marché » selon la règle choisie dans strategy.exit_rule.
    regimes : sortie de rolling_filtered_regimes (colonnes rang_0 = calme ... dernière = stress).
      stress_only : P(stress)            -> on sort seulement en crise (règle principale, choisie a priori)
      not_calm    : 1 - P(calme)         -> on sort dès que le marché n'est plus calme (robustesse)"""
    regle = s.get("exit_rule", "stress_only")
    if regle not in REGLES_SORTIE:
        raise ValueError(f"strategy.exit_rule doit être l'un de {REGLES_SORTIE}, reçu : {regle!r}")
    if regle == "stress_only":
        return regimes.iloc[:, -1].rename("p_sortie")
    return (1.0 - regimes.iloc[:, 0]).rename("p_sortie")


def exposure_from_stress(stress: pd.Series, s: dict, binary: bool = False) -> pd.Series:
    """Transforme une probabilité de sortie (modèle) ou un signal 0/1 (règle naïve) en exposition au marché.
    Si P(sortie) > seuil, on prend exposure_out (0 = tout en liquidités), sinon exposure_in (1 = investi).
    Les dates sans signal (NaN) restent NaN : on n'investit pas sans information."""
    sig = stress if binary else (stress > s["threshold"]).astype(float).where(stress.notna())
    return (s["exposure_in"] + (s["exposure_out"] - s["exposure_in"]) * sig).rename("exposure")


def strategy_returns(asset_ret: pd.Series, exposure: pd.Series, rf: pd.Series, s: dict) -> pd.DataFrame:
    """Rendements de la stratégie. L'exposition DÉCIDÉE en t est appliquée au rendement de t+delay
    (delay >= 1) : c'est la protection contre le look-ahead. Coûts proportionnels aux variations d'exposition.
    Colonnes : exposure (appliquée), gross (avant coûts), net (après coûts), turnover."""
    if s["delay"] < 1:
        raise ValueError(f"strategy.delay doit être >= 1 (protection contre le look-ahead), reçu : {s['delay']}")
    w = exposure.shift(s["delay"]).reindex(asset_ret.index)
    valid = w.notna()
    w, a, f = w[valid], asset_ret[valid], rf.reindex(asset_ret.index)[valid]
    turnover = w.diff().abs().fillna(0.0)
    cost = turnover * s["transaction_cost_bp"] / 1e4
    gross = w * a + (1 - w) * f                  # part investie rapporte l'actif, le reste rapporte le sans-risque
    net = gross - cost
    return pd.DataFrame({"exposure": w, "gross": gross, "net": net, "turnover": turnover})