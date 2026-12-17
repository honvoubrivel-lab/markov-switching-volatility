"""Évaluation hors échantillon (J22-J26) : à partir des probabilités filtrées déjà calculées par la boucle OOS,
construit les 3 stratégies (Markov-switching, règle naïve, buy-and-hold) et leurs métriques.
Aucun modèle n'est estimé ici : on lit les signaux produits par scripts/lancer_boucle_oos.py.

Chronologie de chaque stratégie : signal calculé avec l'information jusqu'à t -> exposition décidée en t
-> appliquée au rendement de t+delay (voir strategy.py). Toutes les stratégies sont évaluées sur EXACTEMENT
les mêmes dates, avec le même coût de transaction et le même taux sans risque."""
from __future__ import annotations
import numpy as np
import pandas as pd
from .benchmark import naive_vol_signal
from .metrics import performance_summary
from .returns import periods_per_year, risk_free_series
from .strategy import exposure_from_stress, risk_off_probability, strategy_returns

CLES = ("markov", "naive", "buy_hold")


def noms_strategies(cfg: dict) -> dict:
    """Libellés affichés (construits à partir de la config : K, fenêtres du benchmark, règle de sortie)."""
    b = cfg["benchmark_naive"]
    regle = {"stress_only": "sortie si crise", "not_calm": "sortie si non calme"}[cfg["strategy"].get("exit_rule", "stress_only")]
    return {"markov": f"Markov-switching (K={cfg['model']['k_regimes']}, {regle})",
            "naive": f"Règle naïve (vol {b['short_window']}j / {b['long_window']}j)",
            "buy_hold": "Buy and hold"}


def evaluer(ret_log: pd.Series, regimes: pd.DataFrame, cfg: dict) -> dict:
    """ret_log : rendements de l'actif (type data.return_type) ; regimes : probabilités filtrées OOS
    (colonnes rang_0 = calme ... dernière = stress). Renvoie un dictionnaire :
      table    : métriques par stratégie (nettes de coûts) ; net / brut : rendements simples par jour ;
      exposure : exposition réellement appliquée chaque jour ; periode : (début, fin) de l'évaluation."""
    s, ev = cfg["strategy"], cfg["evaluation"]
    ppy = periods_per_year(cfg)
    r_simple = np.expm1(ret_log) if cfg["data"]["return_type"] == "log" else ret_log      # rendements SIMPLES (cf. metrics.py)
    rf = risk_free_series(cfg, r_simple.index)
    if rf.isna().any():
        raise ValueError("Le taux sans risque a des valeurs manquantes sur la période : vérifier risk_free (source/csv_path)")

    expo = {
        "markov": exposure_from_stress(risk_off_probability(regimes, s), s),
        "naive": exposure_from_stress(naive_vol_signal(ret_log, cfg), s, binary=True),
        "buy_hold": pd.Series(1.0, index=r_simple.index, name="exposure"),
    }
    res = {k: strategy_returns(r_simple, e.reindex(r_simple.index), rf, s) for k, e in expo.items()}

    # dates communes aux trois stratégies, puis fenêtre d'évaluation demandée dans la config
    idx = res["markov"].index
    for k in CLES[1:]:
        idx = idx.intersection(res[k].index)
    if ev["oos_start"]:
        idx = idx[idx >= pd.Timestamp(ev["oos_start"])]
    if ev["oos_end"]:
        idx = idx[idx <= pd.Timestamp(ev["oos_end"])]
    if len(idx) < 2:
        raise ValueError("Moins de 2 dates communes : vérifier oos_start/oos_end et le fichier de probabilités")

    net = pd.DataFrame({k: res[k].loc[idx, "net"] for k in CLES})
    brut = pd.DataFrame({k: res[k].loc[idx, "gross"] for k in CLES})
    expo_app = pd.DataFrame({k: res[k].loc[idx, "exposure"] for k in CLES})
    annees = len(idx) / ppy
    lignes = {}
    for k in CLES:
        p = performance_summary(net[k], rf, ppy)
        brut_p = performance_summary(brut[k], rf, ppy)
        chg = res[k].loc[idx, "turnover"]
        lignes[k] = {**p,
                     "sharpe_brut": brut_p["sharpe"],
                     "hors_marche_pct": float((expo_app[k] < 0.5).mean()),
                     "changements_par_an": float((chg > 0).sum() / annees),
                     "cout_annuel": float((brut[k] - net[k]).sum() / annees)}
    table = pd.DataFrame(lignes).T
    table.index = [noms_strategies(cfg)[k] for k in CLES]
    ordre = ["ann_return_geo", "ann_vol", "sharpe", "max_drawdown", "sharpe_brut",
             "hors_marche_pct", "changements_par_an", "cout_annuel", "n_obs"]
    return {"table": table[ordre], "net": net, "brut": brut, "exposure": expo_app, "periode": (idx[0], idx[-1])}