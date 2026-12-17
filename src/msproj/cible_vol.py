"""Extension « cible de volatilité » : de la prévision du risque à l'exposition, puis aux tests.

Chaîne : variance prévue pour demain (prevision_vol.py) -> poids w* = min(plafond, cible / vol prévue annualisée)
-> bande de non-échange -> exposition DÉCIDÉE en t -> strategy_returns (délai, coûts, taux sans risque : le MÊME code que
les autres stratégies du projet) -> métriques, test de qualité de prévision (QLIKE + Diebold-Mariano HAC), bootstrap apparié.

Rien n'est estimé ici : on lit les probabilités filtrées et les paramètres déjà calculés par la boucle OOS.
Les formules et leurs démonstrations sont dans docs/formules_cible_vol.md ; le protocole figé dans docs/extension_cible_vol.md."""
from __future__ import annotations
import math
import numpy as np
import pandas as pd
from .evaluation import evaluer
from .metrics import performance_summary
from .prevision_vol import (ParametresRegimes, perte_qlike, prevision_pour_le_jour, prevision_variance_markov,
                            variance_ewma, variance_vol_courte)
from .returns import periods_per_year, risk_free_series
from .strategy import exposure_from_stress, risk_off_probability, strategy_returns

TOL = 1e-12                       # tolérance numérique pour comparer un écart d'exposition à la bande
PREVISIONS = ("markov", "ewma", "volcourte")


def charger_entrees(cfg: dict, fichier_probas: str, fichier_parametres: str):
    """Rendements log de l'actif, probabilités filtrées OOS et paramètres des ré-estimations (même lecture que evaluer_strategies.py).
    Renvoie (ret_log, regimes, params, partiel) ; partiel = la boucle n'est pas arrivée à la fin des données."""
    from pathlib import Path
    from .data import clean_prices, load_prices
    from .prevision_vol import charger_parametres
    from .returns import compute_returns
    out = Path(cfg["project"]["output_dir"])
    for f in (out / fichier_probas, out / fichier_parametres):
        if not f.exists():
            raise FileNotFoundError(f"Fichier manquant : {f}")
    regimes = pd.read_csv(out / fichier_probas, index_col=0, parse_dates=True)
    if regimes.shape[1] != cfg["model"]["k_regimes"]:
        raise ValueError(f"Le fichier de probabilités a {regimes.shape[1]} régimes mais model.k_regimes = {cfg['model']['k_regimes']}")
    params = charger_parametres(out / fichier_parametres)
    if params.k != regimes.shape[1]:
        raise ValueError(f"{params.k} régimes dans les paramètres, {regimes.shape[1]} dans les probabilités")
    px, _ = clean_prices(load_prices(cfg), cfg)
    actif = cfg["data"]["trading_asset"] if cfg["data"]["trading_asset"] in px.columns else px.columns[0]
    ret = compute_returns(px[actif], cfg["data"]["return_type"]).rename(actif)
    partiel = bool(regimes.index[-1] < ret.index[-1] - pd.Timedelta(days=7))
    return ret, regimes, params, partiel


def noms(ext: dict) -> dict:
    """Libellés affichés, construits à partir de la config."""
    return {"markov_cible": "Markov-cible (K=3)", "ewma_cible": f"EWMA-cible (lambda {ext['ewma_lambda']})",
            "volcourte_cible": f"Vol {ext['fenetre_vol_courte']} j-cible", "binaire_a": "Règle binaire (a)",
            "buy_hold": "Buy and hold", "bh_melange": "B&H mélangé au T-bill (calibré APRÈS COUP)"}


# ----------------------------------------------------------------------------------------------------------------------
# 1. Du risque prévu à l'exposition
# ----------------------------------------------------------------------------------------------------------------------
def poids_cible(variance: pd.Series, cible: float, plafond: float, ppy: int) -> pd.Series:
    """w* = min(plafond, cible / vol prévue annualisée), vol prévue = racine(variance quotidienne x ppy).
    Plafond 1 = aucun levier. Les dates sans prévision (NaN) restent NaN."""
    if cible <= 0 or plafond <= 0:
        raise ValueError("cible et plafond doivent être > 0")
    v = pd.Series(variance, dtype=float)
    if (v.dropna() <= 0).any():
        raise ValueError("variance prévue <= 0 : poids non défini")
    return (cible / np.sqrt(v * ppy)).clip(upper=plafond).rename("w_star")


def appliquer_bande(w_star: pd.Series, bande: float) -> pd.Series:
    """Bande de non-échange : l'exposition détenue ne change que si l'écart avec w* DÉPASSE la bande (strictement,
    à TOL près pour ne pas dépendre de l'arrondi des flottants). Première date : exposition = w*.
    Quand on change, on va jusqu'à w* (pas à mi-chemin). Conséquence : |détenue - w*| <= bande à toutes les dates."""
    if bande < 0:
        raise ValueError("la bande doit être >= 0")
    w = w_star.to_numpy(float)
    ok = ~np.isnan(w)
    if not ok.any():
        raise ValueError("aucun poids cible disponible")
    debut = int(np.argmax(ok))
    if not ok[debut:].all():
        raise ValueError("poids cible manquant après la première date : prévision incomplète")
    h = np.full(len(w), np.nan)
    courant = w[debut]
    for i in range(debut, len(w)):
        if abs(w[i] - courant) > bande + TOL:
            courant = w[i]
        h[i] = courant
    return pd.Series(h, index=w_star.index, name="exposure")


def verifier_couverture(params: ParametresRegimes, dates: pd.DatetimeIndex, pas: int) -> None:
    """Garde-fou : chaque date de décision doit avoir des paramètres RÉCENTS (ré-estimation vieille de moins de `pas` dates).
    Sans ce contrôle, un fichier de paramètres incomplet ferait utiliser en silence de vieux paramètres.
    Chaque date de ré-estimation doit elle-même être une date de décision."""
    pos_dates = dates.get_indexer(params.dates)
    if (pos_dates < 0).any():
        raise ValueError("une date de ré-estimation du fichier de paramètres n'est pas une date de probabilité filtrée")
    pos = np.arange(len(dates))
    j = np.searchsorted(pos_dates, pos, side="right") - 1
    if (j < 0).any():
        raise ValueError("des dates de décision précèdent la première ré-estimation")
    age = pos - pos_dates[j]
    if age.max() >= pas:
        raise ValueError(f"paramètres trop anciens : jusqu'à {age.max()} dates depuis la dernière ré-estimation (pas = {pas}) ; "
                         "fichier de paramètres incomplet ?")


def previsions(ret_log: pd.Series, regimes: pd.DataFrame, params: ParametresRegimes, ext: dict) -> pd.DataFrame:
    """Variances QUOTIDIENNES prévues à la clôture de chaque date de décision t (pour le rendement de t+1) par les trois méthodes,
    plus pi(t+1|t). Index = dates de décision (celles du fichier de probabilités filtrées)."""
    if not regimes.index.isin(ret_log.index).all():
        raise ValueError("des dates de probabilités filtrées n'existent pas dans les rendements")
    mk = prevision_variance_markov(regimes, params)
    ew = variance_ewma(ret_log, ext["ewma_lambda"], ext["ewma_init"]).reindex(regimes.index)
    vc = variance_vol_courte(ret_log, ext["fenetre_vol_courte"]).reindex(regimes.index)
    out = pd.DataFrame({"markov": mk["variance"], "ewma": ew, "volcourte": vc}).join(mk.drop(columns="variance"))
    if out[list(PREVISIONS)].isna().any().any():
        raise ValueError("prévision manquante sur une date de décision (historique insuffisant pour l'EWMA ou la vol courte)")
    return out


def expositions(prev: pd.DataFrame, ext: dict, ppy: int, cible: float | None = None, bande: float | None = None):
    """Exposition détenue (décidée en t) et poids cible w*, pour chaque méthode de prévision."""
    cible = ext["cible"] if cible is None else cible
    bande = ext["bande"] if bande is None else bande
    w = pd.DataFrame({k: poids_cible(prev[k], cible, ext["plafond"], ppy) for k in PREVISIONS})
    h = pd.DataFrame({k: appliquer_bande(w[k], bande) for k in PREVISIONS})
    return h, w


def rendements_cible(r_simple: pd.Series, expo: pd.DataFrame, rf: pd.Series, s: dict, idx: pd.DatetimeIndex) -> dict:
    """strategy_returns (le même code que les autres stratégies : délai, coûts, taux sans risque) sur les dates idx.
    Comme dans evaluation.py, l'exposition est d'abord réindexée sur TOUTES les dates de rendement."""
    res = {}
    for k in expo.columns:
        r = strategy_returns(r_simple, expo[k].reindex(r_simple.index), rf, s)
        if not idx.isin(r.index).all():
            raise ValueError(f"la stratégie {k} n'a pas de rendement sur toutes les dates d'évaluation")
        res[k] = r.loc[idx]
    return res


def poids_calibre_apres_coup(r: pd.Series, rf: pd.Series, cible: float, ppy: int) -> float:
    """Poids constant c du buy & hold mélangé au T-bill dont la volatilité réalisée sur la période vaut exactement la cible.
    CALIBRÉ APRÈS COUP (il utilise toute la période) : référence descriptive, pas une stratégie implémentable. Bissection."""
    def vol(c):
        return float((c * r + (1.0 - c) * rf).std(ddof=1) * math.sqrt(ppy))
    if vol(1.0) <= cible:
        return 1.0
    if vol(0.0) >= cible:
        return 0.0
    lo, hi = 0.0, 1.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if vol(mid) < cible else (lo, mid)
    return 0.5 * (lo + hi)


# ----------------------------------------------------------------------------------------------------------------------
# 2. Métriques descriptives
# ----------------------------------------------------------------------------------------------------------------------
def vol_par_annee(net: pd.Series, ppy: int, annee_min_obs: int) -> pd.Series:
    """Volatilité annualisée par année civile (écart-type ddof=1 x racine(ppy)). Les années avec moins de `annee_min_obs`
    rendements (années partielles aux deux bouts de l'échantillon) sont écartées : trop peu de jours pour estimer une volatilité."""
    g = net.groupby(net.index.year)
    vol, n = g.std(ddof=1) * math.sqrt(ppy), g.count()
    return vol[n >= annee_min_obs].rename("vol_annuelle")


def resume_strategie(net: pd.Series, brut: pd.Series, expo: pd.Series, turnover: pd.Series, rf: pd.Series,
                     ext: dict, ppy: int, cible: float) -> dict:
    """Une ligne de tableau : performance (nette de coûts) + indicateurs de ciblage de volatilité."""
    p = performance_summary(net, rf, ppy)
    annees = len(net) / ppy
    va = vol_par_annee(net, ppy, ext["annee_min_obs"])
    return {"ann_return_geo": p["ann_return_geo"], "ann_vol": p["ann_vol"], "sharpe": p["sharpe"],
            "max_drawdown": p["max_drawdown"], "expo_moyenne": float(expo.mean()),
            "changements_par_an": float((turnover > 0).sum() / annees), "rotation_annuelle": float(turnover.sum() / annees),
            "cout_annuel": float((brut - net).sum() / annees),
            "ecart_cible_moyen": float((va - cible).abs().mean()) if len(va) else float("nan"),
            "annees_vol_sup_seuil": int((va > ext["seuil_vol_excessive"] * cible).sum()), "n_annees": int(len(va)),
            "n_obs": p["n_obs"]}


# ----------------------------------------------------------------------------------------------------------------------
# 3. Inférence : Diebold-Mariano HAC sur QLIKE ; bootstrap par blocs circulaires apparié
# ----------------------------------------------------------------------------------------------------------------------
def diebold_mariano_hac(d, lags: int = 10) -> dict:
    """Test de Diebold-Mariano sur le différentiel de perte d_t = L1_t - L2_t (H0 : E[d] = 0), variance de long terme de
    Newey-West (noyau de Bartlett, `lags` retards) : LRV = g0 + 2 somme_{j=1..lags} (1 - j/(lags+1)) g_j, g_j = (1/T) somme (d_t - d)(d_{t-j} - d).
    stat = moyenne(d) / racine(LRV / T), p-value bilatérale par la loi normale. d < 0 : la prévision 1 est meilleure (perte plus faible)."""
    d = np.asarray(d, dtype=float)
    if np.isnan(d).any():
        raise ValueError("différentiel de perte avec des valeurs manquantes")
    T = len(d)
    if T <= lags + 1:
        raise ValueError("série trop courte pour le nombre de retards demandé")
    e = d - d.mean()
    lrv = float(e @ e) / T
    for j in range(1, lags + 1):
        lrv += 2.0 * (1.0 - j / (lags + 1.0)) * float(e[j:] @ e[:-j]) / T
    if lrv <= 0:
        return {"moyenne": float(d.mean()), "stat": float("nan"), "p": float("nan"), "lrv": lrv, "n": T}
    z = float(d.mean()) / math.sqrt(lrv / T)
    return {"moyenne": float(d.mean()), "stat": z, "p": math.erfc(abs(z) / math.sqrt(2.0)), "lrv": lrv, "n": T}


def indices_blocs_circulaires(n: int, longueur: int, n_rep: int, rng: np.random.Generator) -> np.ndarray:
    """(n_rep, n) indices d'un bootstrap par blocs CIRCULAIRES : blocs de `longueur` dates consécutives (on reboucle à la fin),
    départs tirés uniformément ; on garde les n premiers indices."""
    nb = -(-n // longueur)
    debuts = rng.integers(0, n, size=(n_rep, nb))
    return ((debuts[:, :, None] + np.arange(longueur)[None, None, :]) % n).reshape(n_rep, -1)[:, :n]


def _stats_matrice(r: np.ndarray, rf: np.ndarray, ppy: int) -> np.ndarray:
    """(Sharpe, vol, rendement géométrique) pour chaque ligne de r (rendements simples), mêmes formules que metrics.performance_summary."""
    ex = r - rf
    sharpe = ex.mean(axis=1) / ex.std(axis=1, ddof=1) * math.sqrt(ppy)
    vol = r.std(axis=1, ddof=1) * math.sqrt(ppy)
    geo = np.exp(ppy * np.log1p(r).mean(axis=1)) - 1.0
    return np.stack([sharpe, vol, geo], axis=1)


STATS = ("sharpe", "vol", "rend_geo")


def bootstrap_apparie(net: pd.DataFrame, rf: pd.Series, paires: list, ppy: int, longueur: int, n_rep: int,
                      niveau: float, chunk: int, seed: int) -> pd.DataFrame:
    """Différences (a - b) de Sharpe, volatilité et rendement géométrique, bootstrap par blocs circulaires APPARIÉ
    (les mêmes dates sont tirées pour toutes les stratégies). IC à `niveau` par percentiles (non studentisé) ; p-value par recentrage :
    p = (1 + #{|theta* - theta| >= |theta|}) / (n_rep + 1). Descriptif : aucune correction de multiplicité."""
    cols = list(net.columns)
    R = net.to_numpy(float)
    f = rf.reindex(net.index).to_numpy(float)
    n = len(R)
    obs = {k: _stats_matrice(R[:, [i]].T, f[None, :], ppy)[0] for i, k in enumerate(cols)}
    rng = np.random.default_rng(seed)
    dist = {p: [] for p in paires}
    reste = n_rep
    while reste > 0:
        m = min(chunk, reste)
        idx = indices_blocs_circulaires(n, longueur, m, rng)
        fb = f[idx]
        st = {k: _stats_matrice(R[idx, i], fb, ppy) for i, k in enumerate(cols)}
        for a, b in paires:
            dist[(a, b)].append(st[a] - st[b])
        reste -= m
    lignes = []
    alpha = 1.0 - niveau
    for a, b in paires:
        D = np.concatenate(dist[(a, b)], axis=0)
        theta = obs[a] - obs[b]
        for j, nom in enumerate(STATS):
            lo, hi = np.quantile(D[:, j], [alpha / 2, 1 - alpha / 2])
            p = (1 + np.sum(np.abs(D[:, j] - theta[j]) >= abs(theta[j]) - 1e-15)) / (n_rep + 1)
            lignes.append({"a": a, "b": b, "statistique": nom, "difference": float(theta[j]),
                           "ic_bas": float(lo), "ic_haut": float(hi), "p": float(p)})
    return pd.DataFrame(lignes)


# ----------------------------------------------------------------------------------------------------------------------
# 4. Orchestration
# ----------------------------------------------------------------------------------------------------------------------
def executer(ret_log: pd.Series, regimes: pd.DataFrame, params: ParametresRegimes, cfg: dict,
             bootstrap: bool = True, sensibilites: bool = True) -> dict:
    """Calcule toute l'extension. Renvoie un dictionnaire de tableaux (voir la fin de la fonction)."""
    if cfg["data"]["return_type"] != "log":
        raise ValueError("l'extension prévoit la variance des rendements LOGARITHMIQUES : data.return_type doit valoir log")
    ext, s, inf = cfg["extension_cible_vol"], cfg["strategy"], cfg["inference"]
    ppy = periods_per_year(cfg)
    r_simple = np.expm1(ret_log)
    rf = risk_free_series(cfg, r_simple.index)
    if rf.isna().any():
        raise ValueError("taux sans risque manquant sur la période")
    nm = noms(ext)

    # dates d'évaluation = EXACTEMENT celles de l'évaluation de base (règle binaire, naïf, buy & hold)
    base = evaluer(ret_log, regimes, cfg)
    idx = base["net"].index
    verifier_couverture(params, regimes.index, int(cfg["rolling"]["reestimation_every"]))
    prev = previsions(ret_log, regimes, params, ext)
    held, wstar = expositions(prev, ext, ppy)
    res = rendements_cible(r_simple, held, rf, s, idx)

    # règle binaire (a) et buy & hold : recalculés avec les mêmes fonctions, puis contrôlés contre l'évaluation de base
    exp_bin = exposure_from_stress(risk_off_probability(regimes, s), s)
    res["binaire_a"] = strategy_returns(r_simple, exp_bin.reindex(r_simple.index), rf, s).loc[idx]
    res["buy_hold"] = strategy_returns(r_simple, pd.Series(1.0, index=r_simple.index), rf, s).loc[idx]
    for k_ext, k_base in (("binaire_a", "markov"), ("buy_hold", "buy_hold")):
        if not np.allclose(res[k_ext]["net"].to_numpy(), base["net"][k_base].to_numpy(), rtol=0, atol=1e-14):
            raise ValueError(f"{k_ext} ne reproduit pas l'évaluation de base : comparaison non valable, arrêt")
    c = poids_calibre_apres_coup(r_simple.loc[idx], rf.loc[idx], ext["cible"], ppy)
    res["bh_melange"] = strategy_returns(r_simple, pd.Series(c, index=r_simple.index), rf, s).loc[idx]

    ordre = ["markov_cible", "ewma_cible", "volcourte_cible", "binaire_a", "buy_hold", "bh_melange"]
    cle_res = {"markov_cible": "markov", "ewma_cible": "ewma", "volcourte_cible": "volcourte"}
    res = {k: res[cle_res.get(k, k)] for k in ordre}
    net = pd.DataFrame({k: res[k]["net"] for k in ordre})
    lignes = {k: resume_strategie(res[k]["net"], res[k]["gross"], res[k]["exposure"], res[k]["turnover"], rf.loc[idx],
                                  ext, ppy, ext["cible"]) for k in ordre}
    table = pd.DataFrame(lignes).T
    table.insert(0, "libelle", [nm[k] for k in ordre])
    annuel = pd.DataFrame({k: vol_par_annee(net[k], ppy, ext["annee_min_obs"]) for k in ordre})

    # qualité de prévision : QLIKE sur les rendements logarithmiques, prévision faite au jour de bourse précédent
    r_idx = ret_log.loc[idx]
    v_jour = {k: prevision_pour_le_jour(prev[k], ret_log.index).loc[idx] for k in PREVISIONS}
    if any(v.isna().any() for v in v_jour.values()):
        raise ValueError("prévision manquante sur une date d'évaluation")
    perte = {k: perte_qlike(r_idx, v_jour[k]).loc[idx] for k in PREVISIONS}
    calib = pd.DataFrame({k: {"qlike_moyen": float(perte[k].mean()),
                              "ecart_type_r_sur_racine_v": float((r_idx / np.sqrt(v_jour[k])).std(ddof=1)),
                              "racine_moyenne_carres": float(np.sqrt(((r_idx / np.sqrt(v_jour[k])) ** 2).mean())),
                              "vol_prevue_moyenne_ann": float(np.sqrt(v_jour[k] * ppy).mean()),
                              "vol_realisee_ann": float(r_idx.std(ddof=1) * math.sqrt(ppy))} for k in PREVISIONS}).T
    tests = []
    for autre in ("ewma", "volcourte"):
        dm = diebold_mariano_hac((perte["markov"] - perte[autre]).to_numpy(), int(ext["hac_lags"]))
        tests.append({"comparaison": f"QLIKE Markov - {autre}", **dm, "seuil": ext["seuil_test"],
                      "significatif": bool(dm["p"] < ext["seuil_test"]),
                      "meilleur": "Markov" if dm["moyenne"] < 0 else autre})
    tests = pd.DataFrame(tests)

    out = {"table": table, "annuel": annuel, "calibration": calib, "tests": tests, "net": net, "idx": idx,
           "expositions": pd.DataFrame({k: res[k]["exposure"] for k in ordre}), "previsions": prev, "w_star": wstar,
           "poids_calibre": c, "ppy": ppy, "rf": rf.loc[idx]}

    if bootstrap:
        paires = [("markov_cible", b) for b in ("ewma_cible", "volcourte_cible", "buy_hold", "binaire_a")]
        out["bootstrap"] = bootstrap_apparie(net, rf.loc[idx], paires, ppy, int(inf["block_length"]), int(inf["n_boot"]),
                                             float(inf["ci_level"]), int(inf["chunk"]), int(cfg["project"]["seed"]))
    if sensibilites:                                       # une variante à la fois, les autres paramètres restent ceux de base
        sens = ext["sensibilites"]
        variantes = [("Base", ext["cible"], ext["bande"])]
        variantes += [(f"cible {v:.0%}", v, ext["bande"]) for v in sens["cible"]]
        variantes += [(f"bande {int(round(v * 100))} pts", ext["cible"], v) for v in sens["bande"]]
        lignes = []
        for nom_v, cib, ban in variantes:
            h, _ = expositions(prev, ext, ppy, cible=cib, bande=ban)
            r_v = rendements_cible(r_simple, h, rf, s, idx)
            for k, kk in cle_res.items():
                lignes.append({"variante": nom_v, "cible": cib, "bande": ban, "strategie": nm[k],
                               **resume_strategie(r_v[kk]["net"], r_v[kk]["gross"], r_v[kk]["exposure"], r_v[kk]["turnover"],
                                                  rf.loc[idx], ext, ppy, cib)})
        out["sensibilites"] = pd.DataFrame(lignes)
    return out