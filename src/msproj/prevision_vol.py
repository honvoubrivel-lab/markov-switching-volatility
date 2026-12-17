"""Prévision de la variance de DEMAIN (extension « cible de volatilité »).

Trois prévisions de la variance du rendement log de t+1, toutes faites avec l'information jusqu'à la clôture de t :
  - Markov-switching : pi(t+1|t) = P . pi(t|t), puis variance du mélange de normales ;
  - EWMA (RiskMetrics) : v(t+1|t) = lambda v(t|t-1) + (1 - lambda) r(t)^2 ;
  - variance empirique des n derniers rendements (ddof = 1).
Toutes les séries renvoyées sont indexées par la date de DÉCISION t (et non par la date du rendement prévu).
Pour comparer à un rendement réalisé, passer par prevision_pour_le_jour (décalage d'un jour de bourse).

Convention de la matrice de transition (celle de statsmodels, reprise dans parametres_oos_K<K>.csv) :
  P[a, b] = P(S_t = a | S_{t-1} = b) : chaque COLONNE b somme à 1 ; régimes en ordre de RANG (0 = le plus calme)."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd


@dataclass
class ParametresRegimes:
    """Paramètres de chaque ré-estimation, en ordre de rang.
    dates  : dates de ré-estimation (croissantes) ; mu, sigma2 : (n, K) ; P : (n, K, K) avec P[i, a, b] = P(S_t = a | S_{t-1} = b)."""
    dates: pd.DatetimeIndex
    mu: np.ndarray
    sigma2: np.ndarray
    P: np.ndarray

    @property
    def k(self) -> int:
        return self.mu.shape[1]


def valider_matrice_transition(P: np.ndarray, tol: float = 1e-8) -> None:
    """P (K, K) ou (n, K, K) : entrées >= 0 et chaque COLONNE somme à 1.
    Une matrice transposée par erreur (lignes qui somment à 1 au lieu des colonnes) est refusée,
    sauf si elle est doublement stochastique : ce cas-là ne se détecte que par les tests de simulation."""
    P = np.asarray(P, dtype=float)
    if P.shape[-1] != P.shape[-2]:
        raise ValueError(f"matrice de transition non carrée : {P.shape}")
    if (P < -tol).any():
        raise ValueError("matrice de transition avec des probabilités négatives")
    somme_col = P.sum(axis=-2)
    if not np.allclose(somme_col, 1.0, atol=tol):
        raise ValueError("les colonnes de la matrice de transition ne somment pas à 1 "
                         f"(écart max {np.abs(somme_col - 1).max():.2e}) : matrice transposée par erreur ?")


def charger_parametres(chemin: str | Path) -> ParametresRegimes:
    """Lit parametres_oos_K<K>.csv (colonnes date_reestimation, mu_<a>, sigma2_<a>, p_<a>_<b>).
    Vérifie : dates croissantes et uniques, variances > 0, régimes triés par variance croissante, colonnes de P qui somment à 1."""
    d = pd.read_csv(chemin, parse_dates=["date_reestimation"], float_precision="round_trip")
    d = d.sort_values("date_reestimation").reset_index(drop=True)
    if d["date_reestimation"].duplicated().any():
        raise ValueError("dates de ré-estimation dupliquées dans le fichier de paramètres")
    k = 0
    while f"mu_{k}" in d.columns:
        k += 1
    if k < 2:
        raise ValueError("colonnes mu_<rang> introuvables dans le fichier de paramètres")
    mu = d[[f"mu_{a}" for a in range(k)]].to_numpy(float)
    s2 = d[[f"sigma2_{a}" for a in range(k)]].to_numpy(float)
    P = np.empty((len(d), k, k))
    for a in range(k):
        for b in range(k):
            P[:, a, b] = d[f"p_{a}_{b}"].to_numpy(float)
    if not np.isfinite(mu).all() or not np.isfinite(s2).all() or not np.isfinite(P).all():
        raise ValueError("valeurs manquantes ou infinies dans le fichier de paramètres")
    if (s2 <= 0).any():
        raise ValueError("variance de régime <= 0 dans le fichier de paramètres")
    if (np.diff(s2, axis=1) < 0).any():
        raise ValueError("régimes non triés par variance croissante (rang 0 = calme ... dernier = stress)")
    valider_matrice_transition(P)
    return ParametresRegimes(pd.DatetimeIndex(d["date_reestimation"]), mu, s2, P)


def parametres_en_vigueur(params: ParametresRegimes, dates: pd.DatetimeIndex):
    """Pour chaque date t, les paramètres de la DERNIÈRE ré-estimation <= t (jamais une ré-estimation future).
    Renvoie mu (T, K), sigma2 (T, K), P (T, K, K)."""
    pos = params.dates.searchsorted(pd.DatetimeIndex(dates), side="right") - 1
    if (pos < 0).any():
        premiere = pd.DatetimeIndex(dates)[pos < 0][0].date()
        raise ValueError(f"pas de paramètres en vigueur à la date {premiere} (avant la première ré-estimation)")
    return params.mu[pos], params.sigma2[pos], params.P[pos]


def prevoir_probas(pi: np.ndarray, P: np.ndarray) -> np.ndarray:
    """pi(t+1|t) = P . pi(t|t), pour T dates à la fois : pi (T, K), P (T, K, K) ou (K, K). Renvoie (T, K)."""
    pi = np.asarray(pi, dtype=float)
    P = np.asarray(P, dtype=float)
    valider_matrice_transition(P)
    if P.ndim == 2:
        P = np.broadcast_to(P, (pi.shape[0],) + P.shape)
    return np.einsum("tab,tb->ta", P, pi)


def variance_melange(pi: np.ndarray, mu: np.ndarray, sigma2: np.ndarray) -> np.ndarray:
    """Variance d'un mélange de normales de poids pi : somme_k pi_k (sigma2_k + mu_k^2) - (somme_k pi_k mu_k)^2.
    Tous les arguments : (T, K). Renvoie (T,)."""
    pi, mu, sigma2 = (np.asarray(x, dtype=float) for x in (pi, mu, sigma2))
    m = (pi * mu).sum(axis=1)
    return (pi * (sigma2 + mu ** 2)).sum(axis=1) - m ** 2


def prevision_variance_markov(probas: pd.DataFrame, params: ParametresRegimes) -> pd.DataFrame:
    """Prévision à la clôture de t de la variance (quotidienne) du rendement log de t+1.
    probas : probabilités FILTRÉES pi(t|t) (colonnes rang_0 ... rang_K-1) ; params : paramètres de la dernière ré-estimation <= t.
    Renvoie un DataFrame indexé par t : pi_suiv_<rang> (= pi(t+1|t)) et variance (quotidienne)."""
    if probas.shape[1] != params.k:
        raise ValueError(f"{probas.shape[1]} colonnes de probabilités mais {params.k} régimes dans les paramètres")
    pi = probas.to_numpy(float)
    if not np.isfinite(pi).all() or (np.abs(pi.sum(axis=1) - 1) > 1e-6).any():
        raise ValueError("probabilités filtrées manquantes ou qui ne somment pas à 1")
    mu, s2, P = parametres_en_vigueur(params, probas.index)
    pi_suiv = prevoir_probas(pi, P)
    out = pd.DataFrame(pi_suiv, index=probas.index, columns=[f"pi_suiv_{a}" for a in range(params.k)])
    out["variance"] = variance_melange(pi_suiv, mu, s2)
    return out


def _verifier_rendements(ret: pd.Series) -> None:
    if ret.isna().any():
        raise ValueError("rendements manquants : nettoyer les données avant (clean_prices)")


def variance_ewma(ret: pd.Series, lam: float = 0.94, n_init: int = 250) -> pd.Series:
    """Prévision EWMA de la variance de t+1 faite en t : v(t+1|t) = lam v(t|t-1) + (1 - lam) r(t)^2.
    Initialisation : variance empirique (ddof = 1) des n_init premiers rendements, qui est la prévision faite à la date n_init
    (donc NaN avant). Rendements non centrés (convention RiskMetrics). Lambda n'est pas calibré."""
    _verifier_rendements(ret)
    r = ret.to_numpy(float)
    if len(r) < n_init:
        raise ValueError(f"il faut au moins {n_init} rendements pour initialiser l'EWMA")
    v = np.full(len(r), np.nan)
    v[n_init - 1] = r[:n_init].var(ddof=1)
    for i in range(n_init, len(r)):
        v[i] = lam * v[i - 1] + (1.0 - lam) * r[i] ** 2
    return pd.Series(v, index=ret.index, name="ewma")


def variance_vol_courte(ret: pd.Series, n: int = 20) -> pd.Series:
    """Variance empirique (ddof = 1) des n derniers rendements, utilisée comme prévision de la variance de t+1.
    NaN pour les n - 1 premières dates."""
    _verifier_rendements(ret)
    return ret.rolling(n).var(ddof=1).rename(f"vol{n}")


def prevision_pour_le_jour(prev: pd.Series, index_rendements: pd.DatetimeIndex) -> pd.Series:
    """Aligne une prévision indexée par la date de décision t sur le jour du rendement prévu (jour de bourse suivant).
    Le résultat à la date d contient la prévision faite à la clôture du jour de bourse précédent : même décalage
    d'un jour que strategy.py (delay = 1). La dernière prévision n'a pas de rendement à prévoir : elle disparaît."""
    return prev.reindex(index_rendements).shift(1)


def perte_qlike(ret: pd.Series, variance: pd.Series) -> pd.Series:
    """Perte QLIKE par jour : r^2 / v + ln v (v : variance prévue pour ce jour). Plus petite = meilleure prévision.
    Les deux séries doivent déjà être alignées sur le jour du rendement (cf. prevision_pour_le_jour)."""
    r, v = ret.align(variance, join="inner")
    if (v.dropna() <= 0).any():
        raise ValueError("variance prévue <= 0 : QLIKE non défini")
    return (r ** 2 / v + np.log(v)).rename("qlike").dropna()