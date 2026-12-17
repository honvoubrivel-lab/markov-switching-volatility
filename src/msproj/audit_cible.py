"""Audit de l'extension « cible de volatilité » : recalculs INDÉPENDANTS (boucles explicites, sans réutiliser les fonctions testées)
et contrôles d'absence de look-ahead. Chaque contrôle renvoie (nom, ok, détail). Utilisé par scripts/audit_cible_vol.py."""
from __future__ import annotations
import bisect
import math
import numpy as np
import pandas as pd
from .prevision_vol import ParametresRegimes, prevision_variance_markov, variance_ewma, variance_vol_courte
from .returns import periods_per_year, risk_free_series

PREV = ("markov", "ewma", "volcourte")


def _boucle_markov(regimes: pd.DataFrame, params: ParametresRegimes) -> np.ndarray:
    """Variance prévue du mélange, écrite avec des sommes explicites : pi(t+1|t)_a = somme_b P[a][b] pi_b(t|t), puis
    E[Var|S] + Var(E|S) = somme pi (s2 + mu^2) - (somme pi mu)^2. Paramètres = dernière ré-estimation <= t (bisection sur les dates)."""
    dates_p, K = list(params.dates), params.k
    pis, out = regimes.to_numpy(float), []
    for i, t in enumerate(regimes.index):
        j = bisect.bisect_right(dates_p, t) - 1
        P, mu, s2 = params.P[j], params.mu[j], params.sigma2[j]
        suiv = [sum(P[a, b] * pis[i, b] for b in range(K)) for a in range(K)]
        m = sum(suiv[a] * mu[a] for a in range(K))
        out.append(sum(suiv[a] * (s2[a] + mu[a] ** 2) for a in range(K)) - m * m)
    return np.array(out)


def _boucle_ewma(r: np.ndarray, lam: float, n0: int) -> np.ndarray:
    m = sum(r[:n0]) / n0
    v = sum((x - m) ** 2 for x in r[:n0]) / (n0 - 1)
    out = np.full(len(r), np.nan)
    out[n0 - 1] = v
    for i in range(n0, len(r)):
        v = lam * v + (1.0 - lam) * r[i] ** 2
        out[i] = v
    return out


def _var_empirique(x) -> float:
    m = sum(x) / len(x)
    return sum((y - m) ** 2 for y in x) / (len(x) - 1)


def _boucle_exposition(v_quot: np.ndarray, cible: float, plafond: float, bande: float, ppy: int):
    """w* = min(plafond, cible / racine(v x ppy)), puis bande : on ne change que si l'écart dépasse la bande."""
    w = [min(plafond, cible / math.sqrt(v * ppy)) for v in v_quot]
    h, cour = [], w[0]
    for x in w:
        if abs(x - cour) > bande + 1e-12:
            cour = x
        h.append(cour)
    return np.array(w), np.array(h)


def controles(ret_log: pd.Series, regimes: pd.DataFrame, params: ParametresRegimes, cfg: dict, out: dict,
              perf_base: pd.DataFrame | None = None) -> list:
    ext, s = cfg["extension_cible_vol"], cfg["strategy"]
    ppy = periods_per_year(cfg)
    res = []
    prev, idx = out["previsions"], out["idx"]

    def ajouter(nom, ok, detail=""):
        res.append((nom, bool(ok), detail))

    # 0. entrées
    somme = regimes.sum(axis=1)
    ajouter("Probabilités filtrées : dans [0, 1], somme 1, sans valeur manquante",
            regimes.notna().all().all() and (regimes.min().min() >= -1e-12) and (regimes.max().max() <= 1 + 1e-12)
            and (np.abs(somme - 1) < 1e-6).all(), f"écart max à 1 : {np.abs(somme - 1).max():.1e}")
    ajouter("Dates de décision : toutes dans les rendements, strictement croissantes",
            regimes.index.isin(ret_log.index).all() and regimes.index.is_monotonic_increasing and regimes.index.is_unique)
    ajouter("Première ré-estimation <= première date de décision", params.dates[0] <= regimes.index[0],
            f"{params.dates[0].date()} / {regimes.index[0].date()}")

    # 1. recalcul indépendant des trois prévisions (boucles explicites)
    ref_mk = _boucle_markov(regimes, params)
    e = np.abs(ref_mk - prev["markov"].to_numpy()).max() / np.abs(ref_mk).max()
    ajouter("Prévision Markov = recalcul par boucle explicite (toutes les dates)", e < 1e-10, f"écart relatif max {e:.1e}")
    r = ret_log.to_numpy(float)
    pos = ret_log.index.get_indexer(regimes.index)
    ew = _boucle_ewma(r, ext["ewma_lambda"], ext["ewma_init"])[pos]
    e = np.abs(ew - prev["ewma"].to_numpy()).max() / np.abs(ew).max()
    ajouter("Prévision EWMA = recalcul par boucle explicite", e < 1e-10, f"écart relatif max {e:.1e}")
    n = ext["fenetre_vol_courte"]
    vc = np.array([_var_empirique(r[i - n + 1:i + 1]) for i in pos])
    e = np.abs(vc - prev["volcourte"].to_numpy()).max() / np.abs(vc).max()
    ajouter(f"Prévision vol {n} j = recalcul par boucle explicite", e < 1e-10, f"écart relatif max {e:.1e}")

    # 2. pas de look-ahead : supprimer le futur ne change pas la prévision de t
    ok, details = True, []
    for frac in (0.25, 0.5, 0.75):
        cut = regimes.index[int(len(regimes) * frac)]
        m = params.dates <= cut
        p_cut = ParametresRegimes(params.dates[m], params.mu[m], params.sigma2[m], params.P[m])
        mk = prevision_variance_markov(regimes.loc[:cut], p_cut)["variance"]
        ew_c = variance_ewma(ret_log.loc[:cut], ext["ewma_lambda"], ext["ewma_init"]).reindex(mk.index)
        vc_c = variance_vol_courte(ret_log.loc[:cut], n).reindex(mk.index)
        sel = prev.loc[:cut]
        for k, v in (("markov", mk), ("ewma", ew_c), ("volcourte", vc_c)):
            egal = np.array_equal(sel[k].to_numpy(), v.to_numpy())
            ok &= egal
            if not egal:
                details.append(f"{k} @ {cut.date()}")
    ajouter("Prévision à t inchangée si on supprime le futur (3 dates de coupure, 3 méthodes)", ok, ", ".join(details))

    # 3. exposition : w* et exposition détenue recalculés ; exposition APPLIQUÉE en t = exposition décidée en t-1
    ok_w, ok_h, ok_d, max_bande = True, True, True, 0.0
    for k in PREV:
        w_ref, h_ref = _boucle_exposition(prev[k].to_numpy(), ext["cible"], ext["plafond"], ext["bande"], ppy)
        ok_w &= np.allclose(w_ref, out["w_star"][k].to_numpy(), rtol=1e-12, atol=0)
        max_bande = max(max_bande, float(np.abs(h_ref - w_ref).max()))
        ok_h &= bool((h_ref >= 0).all() and (h_ref <= ext["plafond"] + 1e-12).all())
        detenue = pd.Series(h_ref, index=regimes.index)
        pos_d = ret_log.index.get_indexer(idx)
        veille = ret_log.index[pos_d - 1]                                     # jour de bourse précédent
        att = detenue.reindex(veille).to_numpy()
        appl = out["expositions"][{"markov": "markov_cible", "ewma": "ewma_cible", "volcourte": "volcourte_cible"}[k]].to_numpy()
        ok_d &= bool(np.array_equal(att, appl))
    ajouter("Poids cible w* = recalcul par boucle explicite", ok_w)
    ajouter("Exposition détenue : entre 0 et le plafond (aucun levier)", ok_h)
    ajouter("Bande respectée : |détenue - w*| <= bande à toutes les dates", max_bande <= ext["bande"] + 1e-12, f"écart max {max_bande:.4f}")
    ajouter("Exposition appliquée en t = exposition décidée au jour de bourse précédent (3 méthodes)", ok_d)

    # 4. coûts, taux sans risque et rendements recalculés à la main
    r_simple = np.expm1(ret_log)
    rf = risk_free_series(cfg, r_simple.index)
    cout = s["transaction_cost_bp"] / 1e4
    ok_net, ecart = True, 0.0
    for k in ("markov_cible", "ewma_cible", "volcourte_cible", "binaire_a", "buy_hold", "bh_melange"):
        w = out["expositions"][k]
        veille_w = w.shift(1)
        net_ref = w * r_simple.loc[idx] + (1 - w) * rf.loc[idx] - (w - veille_w).abs() * cout
        net_ref = net_ref.iloc[1:]
        ecart = max(ecart, float((net_ref - out["net"][k].iloc[1:]).abs().max()))
    ajouter("Rendement net = w r + (1-w) rf - coût x |variation d'exposition| (6 stratégies, dates 2 à T)", ecart < 1e-13, f"écart max {ecart:.1e}")

    # 5. métriques recalculées sans performance_summary
    ok_m, e_m = True, 0.0
    for k in out["net"].columns:
        x = out["net"][k].to_numpy()
        ex = x - out["rf"].to_numpy()
        sh = ex.mean() / ex.std(ddof=1) * math.sqrt(ppy)
        vol = x.std(ddof=1) * math.sqrt(ppy)
        riche = np.cumprod(1 + x)
        geo = riche[-1] ** (ppy / len(x)) - 1
        dd = (riche / np.maximum.accumulate(riche) - 1).min()
        t = out["table"].loc[k]
        e_k = max(abs(sh - t["sharpe"]), abs(vol - t["ann_vol"]), abs(geo - t["ann_return_geo"]), abs(dd - t["max_drawdown"]))
        e_m = max(e_m, e_k)
    ajouter("Sharpe, volatilité, rendement géométrique et drawdown recalculés (6 stratégies)", e_m < 1e-10, f"écart max {e_m:.1e}")

    # 6. QLIKE et Diebold-Mariano recalculés, avec l'alignement explicite (prévision du jour de bourse précédent)
    pos_d = ret_log.index.get_indexer(idx)
    veille = ret_log.index[pos_d - 1]
    perte = {}
    for k in PREV:
        v = prev[k].reindex(veille).to_numpy()
        x = ret_log.loc[idx].to_numpy()
        perte[k] = np.array([xi ** 2 / vi + math.log(vi) for xi, vi in zip(x, v)])
    ok_q = all(abs(perte[k].mean() - out["calibration"].loc[k, "qlike_moyen"]) < 1e-12 for k in PREV)
    ajouter("QLIKE moyen recalculé par boucle (prévision du jour précédent)", ok_q)
    L = int(ext["hac_lags"])
    ok_dm = True
    for ligne, autre in zip(out["tests"].itertuples(), ("ewma", "volcourte")):
        d = list(perte["markov"] - perte[autre])
        T, m = len(d), sum(d) / len(d)
        gam = [sum((d[t] - m) * (d[t - j] - m) for t in range(j, T)) / T for j in range(L + 1)]
        lrv = gam[0] + 2 * sum((1 - j / (L + 1)) * gam[j] for j in range(1, L + 1))
        z = m / math.sqrt(lrv / T)
        ok_dm &= abs(z - ligne.stat) < 1e-9 and abs(math.erfc(abs(z) / math.sqrt(2)) - ligne.p) < 1e-12
    ajouter("Diebold-Mariano HAC recalculé par double boucle (2 tests)", ok_dm)

    # 7. mêmes dates que l'évaluation de base ; lien avec performance_strategies.csv s'il existe
    ajouter("Les 6 stratégies sont évaluées sur exactement les mêmes dates", out["net"].notna().all().all()
            and out["expositions"].index.equals(out["net"].index), f"{len(idx)} jours, {idx[0].date()} -> {idx[-1].date()}")
    if perf_base is not None:
        t = out["table"]
        e1 = abs(perf_base.iloc[0]["sharpe"] - t.loc["binaire_a", "sharpe"]) + abs(perf_base.iloc[0]["ann_vol"] - t.loc["binaire_a", "ann_vol"])
        e2 = abs(perf_base.iloc[2]["sharpe"] - t.loc["buy_hold", "sharpe"]) + abs(perf_base.iloc[2]["ann_vol"] - t.loc["buy_hold", "ann_vol"])
        ajouter("Règle binaire (a) et buy & hold = performance_strategies.csv (évaluation de base)", e1 < 1e-9 and e2 < 1e-9,
                f"écarts {e1:.1e} / {e2:.1e}")
    return res