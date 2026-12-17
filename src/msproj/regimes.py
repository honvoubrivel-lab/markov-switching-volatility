"""Lecture des régimes estimés (J10-J11) : tableau des paramètres et stabilité de l'estimation."""
from __future__ import annotations
import numpy as np
import pandas as pd
from .model import fit_regime_model, FitResult
from .returns import periods_per_year


def ergodic_probabilities(P: np.ndarray) -> np.ndarray:
    """Probabilités de long terme π de la chaîne : π = P π (P a ses colonnes qui somment à 1).
    C'est le vecteur propre associé à la valeur propre 1, normalisé pour sommer à 1."""
    vals, vecs = np.linalg.eig(P)
    v = np.real(vecs[:, np.argmin(np.abs(vals - 1.0))])
    return v / v.sum()


def regime_table(fr: FitResult, cfg: dict) -> pd.DataFrame:
    """Un tableau lisible par régime : moyenne, volatilité annualisée, persistance, durée, poids long terme.
    'stress' = régime de plus forte variance ; 'calme' = plus faible ; les autres = 'intermediaire'."""
    m, ppy = cfg["model"], periods_per_year(cfg)
    k = m["k_regimes"]
    var = np.array([fr.params[f"sigma2[{i}]"] if m["switching_variance"] else np.nan for i in range(k)])
    if not m["switching_variance"]:
        var = np.full(k, float(fr.result.params.get("sigma2", np.nan)))
    mean = np.array([fr.params[f"const[{i}]"] if m["switching_mean"] else fr.params["const"] for i in range(k)])
    pi = ergodic_probabilities(fr.transition)
    stay = np.diag(fr.transition)
    ordre = np.argsort(var)
    etiquette = {i: "intermediaire" for i in range(k)}
    etiquette[int(ordre[0])] = "calme"
    etiquette[fr.stress_index] = "stress"
    return pd.DataFrame({
        "regime": [etiquette[i] for i in range(k)],
        "moyenne_annualisee": mean * ppy,
        "volatilite_annualisee": np.sqrt(var * ppy),
        "proba_de_rester": stay,
        "duree_moyenne_periodes": 1.0 / (1.0 - stay),
        "poids_long_terme": pi,
    }, index=[f"regime_{i}" for i in range(k)])


def multi_start(y: pd.Series, cfg: dict) -> tuple[pd.DataFrame, FitResult]:
    """Estime le modèle avec plusieurs graines (points de départ différents).
    Renvoie un tableau de comparaison et la meilleure estimation (log-vraisemblance maximale parmi les convergées).
    Si les graines donnent la même vraisemblance, l'optimum est stable ; sinon, il y a des optima locaux."""
    lignes, fits = [], {}
    for sd in cfg["estimation"]["seeds"]:
        fr = fit_regime_model(y, cfg["model"], seed=sd)
        fits[sd] = fr
        t = regime_table(fr, cfg)
        s = t.loc[f"regime_{fr.stress_index}"]
        lignes.append({"graine": sd, "converge": fr.converged, "loglik": fr.loglik,
                       "vol_stress": s["volatilite_annualisee"], "persistance_stress": s["proba_de_rester"],
                       "poids_stress": s["poids_long_terme"]})
    tab = pd.DataFrame(lignes).set_index("graine")
    ok = tab[tab["converge"]]
    if ok.empty:
        raise RuntimeError("Aucune estimation n'a convergé : augmenter search_reps ou simplifier le modèle")
    return tab, fits[int(ok["loglik"].idxmax())]




def compare_specs(y: pd.Series, cfg: dict) -> pd.DataFrame:
    """Compare plusieurs spécifications du modèle (J13) par critères d'information.
    AIC = 2k - 2 log L  et  BIC = k ln(n) - 2 log L, où k = nombre de paramètres et n = nombre d'observations.
    Plus le critère est petit, mieux c'est ; le BIC pénalise davantage la complexité (il préfère les modèles simples).
    Chaque spécification est estimée avec plusieurs graines et on garde la meilleure vraisemblance."""
    import copy
    lignes = []
    for spec in cfg["comparison"]["specs"]:
        c = copy.deepcopy(cfg)
        c["model"].update({k: v for k, v in spec.items() if k != "nom"})
        c["estimation"]["seeds"] = cfg["comparison"]["seeds"]
        tab, best = multi_start(y, c)
        t = regime_table(best, c)
        res = best.result
        ordre = t.sort_values("volatilite_annualisee")
        lignes.append({
            "specification": spec["nom"], "n_parametres": int(len(res.params)), "loglik": best.loglik,
            "AIC": float(res.aic), "BIC": float(res.bic),
            "graines_convergees": f"{int(tab['converge'].sum())}/{len(tab)}",
            "memes_loglik": bool(np.isclose(tab["loglik"].max(), tab[tab['converge']]["loglik"].min(), atol=1e-3)),
            "vol_regimes (%)": " / ".join(f"{100 * v:.0f}" for v in ordre["volatilite_annualisee"]),
            "poids_regimes (%)": " / ".join(f"{100 * w:.0f}" for w in ordre["poids_long_terme"]),
        })
    out = pd.DataFrame(lignes).set_index("specification")
    out["meilleur_AIC"] = out["AIC"] == out["AIC"].min()
    out["meilleur_BIC"] = out["BIC"] == out["BIC"].min()
    return out