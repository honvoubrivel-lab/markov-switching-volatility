"""Enveloppe autour de statsmodels : ajuste un modèle à changements de régime de Markov
(Hamilton 1989) et donne accès aux probabilités de régime."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import pandas as pd
import warnings
import statsmodels.api as sm
from statsmodels.tools.sm_exceptions import ValueWarning, EstimationWarning, ConvergenceWarning

# Avertissement bénin : nos dates (jours de bourse) n'ont pas de fréquence régulière (jours fériés).
# Statsmodels l'ignore pour l'estimation ; on le masque pour ne pas noyer la console.
warnings.filterwarnings("ignore", message="A date index has been provided", category=ValueWarning)



@dataclass
class FitResult:
    """Tout ce que l'on garde d'une estimation."""
    result: object               # objet statsmodels complet (pour le diagnostic)
    stress_index: int            # numéro du régime "stress" parmi 0..K-1
    params: pd.Series            # paramètres estimés (moyennes, variances, transitions)
    transition: np.ndarray       # P[i, j] = P(S_t = i | S_{t-1} = j) ; chaque COLONNE somme à 1
    filtered: pd.DataFrame       # P(S_t = k | y_1..y_t) : seule version utilisable en temps réel
    smoothed: pd.DataFrame       # P(S_t = k | y_1..y_T) : DIAGNOSTIC UNIQUEMENT, jamais dans la boucle OOS
    converged: bool = True       # l'optimiseur a-t-il convergé ? (à vérifier avant d'utiliser les résultats)
    loglik: float = float("nan") # log-vraisemblance maximisée (sert aux comparaisons AIC/BIC)


def _build(y: pd.Series, mcfg: dict):
    """Construit le modèle choisi dans la config (sans l'estimer)."""
    k = mcfg["k_regimes"]
    if mcfg["type"] == "markov_regression":
        # y_t = moyenne(régime) + bruit, avec variance propre à chaque régime si demandé
        return sm.tsa.MarkovRegression(
            y, k_regimes=k, trend=mcfg["trend"],
            switching_trend=mcfg["switching_mean"],
            switching_variance=mcfg["switching_variance"])
    if mcfg["type"] == "markov_autoregression":
        # même chose avec une dynamique autorégressive d'ordre ar_order (Hamilton 1989)
        return sm.tsa.MarkovAutoregression(
            y, k_regimes=k, order=mcfg["ar_order"], trend=mcfg["trend"],
            switching_ar=False, switching_trend=mcfg["switching_mean"],
            switching_variance=mcfg["switching_variance"])
    raise ValueError("model.type doit être markov_regression | markov_autoregression")


def _stress_index(params: pd.Series, mcfg: dict) -> int:
    """Le numéro des régimes est arbitraire d'une estimation à l'autre (problème d'étiquetage).
    On définit donc 'stress' par une propriété, réévaluée à CHAQUE estimation :
    le régime de plus forte variance (ou, sans variance par régime, de moyenne la plus basse)."""
    k = mcfg["k_regimes"]
    if mcfg["switching_variance"]:
        score = np.array([params[f"sigma2[{i}]"] for i in range(k)])
    else:
        score = -np.array([params[f"const[{i}]"] for i in range(k)])
    return int(np.argmax(score))


def fit_regime_model(y: pd.Series, mcfg: dict, seed: int | None = None) -> FitResult:
    """Estime le modèle par maximum de vraisemblance sur la série y."""
    # statsmodels tire des points de départ au hasard pour l'optimisation. Avec le même générateur
    # (même graine), deux estimations sur les mêmes données donnent exactement les mêmes résultats.
    rng = np.random.default_rng(seed)
    # Les itérations EM de statsmodels divergent quand un paramètre ne change pas de régime
    # (ex. moyenne commune aux régimes : const = 1034, vraisemblance NaN). Dans ce cas on les saute
    # et on laisse l'optimiseur numérique travailler depuis les points de départ aléatoires.
    em_iter = mcfg["em_iter"] if mcfg["switching_mean"] else 0
    with warnings.catch_warnings():
        # Avertissement de l'étape EM : statsmodels renormalise des probabilités de transition invalides et continue.
        # Sans gravité : l'optimiseur final corrige, et on vérifie la convergence (FitResult.converged) juste après.
        warnings.filterwarnings("ignore", message="Invalid regime transition probabilities", category=EstimationWarning)
                # Non-convergence : déjà capturée par le drapeau FitResult.converged (et consignée par la boucle) -> pas de bruit console.
        warnings.filterwarnings("ignore", category=ConvergenceWarning)
        res = _build(y, mcfg).fit(em_iter=em_iter, search_reps=mcfg["search_reps"],
                                  maxiter=mcfg["maxiter"], disp=False, rng=rng)
    converged = bool(res.mle_retvals.get("converged", True)) and bool(np.isfinite(res.llf))
    k = mcfg["k_regimes"]
    s = _stress_index(res.params, mcfg)
    cols = [f"regime_{i}" for i in range(k)]
    filt = np.asarray(res.filtered_marginal_probabilities)
    idx = y.index[-len(filt):]
    filtered = pd.DataFrame(filt, index=idx, columns=cols)
    smoothed = pd.DataFrame(np.asarray(res.smoothed_marginal_probabilities), index=idx, columns=cols)
    filtered["stress"] = filtered[f"regime_{s}"]
    smoothed["stress"] = smoothed[f"regime_{s}"]
    P = np.asarray(res.regime_transition)[:, :, 0]
    return FitResult(res, s, res.params, P, filtered, smoothed, converged, float(res.llf))


def filtered_stress_with_params(y: pd.Series, mcfg: dict, params, stress_index: int) -> float:
    """P(stress | y_1..y_t) au DERNIER point de y, avec des paramètres FIGÉS estimés ailleurs.
    Le filtre n'utilise que y_1..y_t : aucune information du futur."""
    res = _build(y, mcfg).filter(params)
    return float(np.asarray(res.filtered_marginal_probabilities)[-1, stress_index])

def regime_order(params: pd.Series, mcfg: dict) -> list[int]:
    """Numéros des régimes classés du plus CALME au plus VOLATIL (le dernier est donc 'stress').
    Même critère que _stress_index, réévalué à chaque estimation : c'est ce qui rend les régimes
    comparables d'une ré-estimation à l'autre malgré le changement arbitraire des numéros."""
    k = mcfg["k_regimes"]
    if mcfg["switching_variance"]:
        score = np.array([params[f"sigma2[{i}]"] for i in range(k)])
    else:
        score = -np.array([params[f"const[{i}]"] for i in range(k)])
    return [int(i) for i in np.argsort(score)]


def filtered_regimes_with_params(y: pd.Series, mcfg: dict, params) -> np.ndarray:
    """Vecteur P(S_t = k | y_1..y_t) au DERNIER point de y (k = 0..K-1, numéros du modèle),
    paramètres figés. N'utilise que y_1..y_t : aucune information du futur."""
    res = _build(y, mcfg).filter(params)
    return np.asarray(res.filtered_marginal_probabilities)[-1, :]