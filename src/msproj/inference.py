"""Tests statistiques (J30-J33) : bootstrap par blocs circulaires apparié et test de Diebold-Mariano à variance HAC."""
from __future__ import annotations
import math
import numpy as np

STATS = ("sharpe", "vol", "rend_geo")


def indices_blocs(T: int, L: int, B: int, rng) -> np.ndarray:
    """B rééchantillons de longueur T, formés de blocs de L jours consécutifs (circulaires : après le dernier jour, on repart du premier)."""
    if not 1 <= L <= T:
        raise ValueError(f"block_length doit être compris entre 1 et {T}, reçu : {L}")
    nb = -(-T // L)                                              # nombre de blocs nécessaires (arrondi au-dessus)
    debuts = rng.integers(0, T, size=(B, nb))
    idx = (debuts[:, :, None] + np.arange(L)[None, None, :]) % T
    return idx.reshape(B, nb * L)[:, :T]


def statistiques(net, rf, ppy: int) -> dict:
    """Sharpe annualisé (excédent / écart-type de l'excédent), volatilité annualisée et rendement géométrique annualisé.
    net, rf : tableaux de forme (..., T) ; on travaille sur le dernier axe."""
    net, rf = np.asarray(net, float), np.asarray(rf, float)
    exc = net - rf
    sd = exc.std(axis=-1, ddof=1)
    sharpe = np.where(sd > 1e-12, exc.mean(axis=-1) / np.where(sd > 1e-12, sd, 1.0) * np.sqrt(ppy), np.nan)
    vol = net.std(axis=-1, ddof=1) * np.sqrt(ppy)
    geo = np.expm1(np.log1p(net).sum(axis=-1) * ppy / net.shape[-1])
    return {"sharpe": sharpe, "vol": vol, "rend_geo": geo}


def bootstrap_difference(net_a, net_b, rf, ppy: int, L: int, B: int, seed: int,
                         ic: float = 0.95, chunk: int = 250) -> dict:
    """Différence A - B de chaque statistique, avec bootstrap par blocs APPARIÉ (mêmes dates pour A et B).
    IC : percentiles de la distribution bootstrap. p-value bilatérale : on recentre la distribution bootstrap
    sur 0 (hypothèse nulle : pas de différence) et on compte les écarts au moins aussi grands que l'écart observé."""
    a, b, f = (np.asarray(x, float) for x in (net_a, net_b, rf))
    T = len(a)
    rng = np.random.default_rng(seed)
    sa, sb = statistiques(a, f, ppy), statistiques(b, f, ppy)
    boot = {k: np.empty(B) for k in STATS}
    fait = 0
    while fait < B:                                              # par paquets, pour ne pas saturer la mémoire
        n = min(chunk, B - fait)
        idx = indices_blocs(T, L, n, rng)
        ba, bb = statistiques(a[idx], f[idx], ppy), statistiques(b[idx], f[idx], ppy)
        for k in STATS:
            boot[k][fait:fait + n] = ba[k] - bb[k]
        fait += n
    alpha = (1 - ic) / 2
    res = {}
    for k in STATS:
        obs = float(sa[k] - sb[k])
        d = boot[k][np.isfinite(boot[k])]
        centre = d - d.mean()
        res[k] = {"obs_a": float(sa[k]), "obs_b": float(sb[k]), "obs": obs,
                  "ic_bas": float(np.quantile(d, alpha)), "ic_haut": float(np.quantile(d, 1 - alpha)),
                  "p": float((1 + np.sum(np.abs(centre) >= abs(obs))) / (len(d) + 1))}
    return res


def dm_hac(d, lags=None) -> dict:
    """Test de Diebold-Mariano sur un différentiel quotidien d_t (ici : rendement net A - rendement net B).
    H0 : espérance de d_t nulle. Variance de long terme de Newey-West (noyau de Bartlett).
    lags=None -> 4*(T/100)^(2/9)."""
    d = np.asarray(d, float)
    T = len(d)
    if lags is None:
        lags = int(4 * (T / 100) ** (2 / 9))
    e = d - d.mean()
    var = float(e @ e) / T
    for l in range(1, lags + 1):
        var += 2 * (1 - l / (lags + 1)) * float(e[l:] @ e[:-l]) / T
    if var <= 0:
        return {"moyenne": float(d.mean()), "z": float("nan"), "p": float("nan"), "lags": lags}
    z = float(d.mean()) / math.sqrt(var / T)
    return {"moyenne": float(d.mean()), "z": z, "p": math.erfc(abs(z) / math.sqrt(2)), "lags": lags}