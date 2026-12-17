"""Boucle out-of-sample : produit, pour chaque date t, la probabilité de stress P(stress | info jusqu'à t)
telle qu'un investisseur pouvait la calculer EN TEMPS RÉEL.

Règles anti look-ahead (design J3) :
  * les paramètres sont estimés sur une fenêtre qui se termine à la date de ré-estimation t0 ;
  * entre deux ré-estimations, les paramètres sont figés et le filtre est mis à jour chaque jour
    avec les seules données y_1..y_t ;
  * on utilise la probabilité FILTRÉE au dernier point, jamais la probabilité lissée ;
  * la décision prise en t sera appliquée au rendement de t+delay (voir strategy.py).
"""
from __future__ import annotations
import gc
import logging
import time
from pathlib import Path
import pandas as pd
import numpy as np
from .model import fit_regime_model, regime_order, filtered_regimes_with_params

log = logging.getLogger(__name__)

ESSAIS_MEMOIRE = 4          # nombre de tentatives si la mémoire de l'ordinateur est saturée
PAUSE_MEMOIRE_S = 10.0      # pause (x numéro de tentative) pour laisser Windows libérer de la mémoire


def _avec_reessais(fonction, quoi: str):
    """Exécute fonction(). Si la mémoire est saturée (MemoryError), on libère ce qu'on peut (gc.collect),
    on attend un peu et on réessaie. Toute autre erreur est relancée telle quelle."""
    for essai in range(1, ESSAIS_MEMOIRE + 1):
        try:
            return fonction()
        except MemoryError as exc:
            log.warning("Mémoire saturée (%s), tentative %d/%d : %s", quoi, essai, ESSAIS_MEMOIRE, exc)
            if essai == ESSAIS_MEMOIRE:
                raise
            gc.collect()
            time.sleep(PAUSE_MEMOIRE_S * essai)


def _estimer_robuste(y: pd.Series, m: dict, seed: int, fallback: int):
    """Estime le modèle ; si l'optimiseur ne converge pas OU si statsmodels plante (ex. « SVD did not converge » quand un
    régime dégénère), retente avec les graines seed+1 ... seed+fallback (et 2 fois plus d'itérations maximales). Règle
    (indépendante de la performance, fixée avant les résultats ; plantages ajoutés par l'amendement A2, 13 oct.) :
      1. on garde la PREMIÈRE estimation qui converge ;
      2. si aucune ne converge, on garde celle de plus forte vraisemblance, marquée non convergée ;
      3. si TOUTES les tentatives plantent, l'erreur est relancée (le bloc est alors signalé non calculé).
    Renvoie (estimation, infos pour le journal d'audit) ; « attempts » compte aussi les tentatives qui ont planté."""
    m_long = {**m, "maxiter": 2 * m["maxiter"]}
    essais, tentatives, derniere_erreur = [], 0, None
    for i in range(fallback + 1):
        tentatives += 1
        try:
            f = fit_regime_model(y, m if i == 0 else m_long, seed=seed + i)
        except (np.linalg.LinAlgError, ValueError, FloatingPointError) as exc:
            derniere_erreur = exc
            continue
        essais.append((seed + i, f))
        if f.converged:
            break
    if not essais:
        raise derniere_erreur
    convergees = [(s, f) for s, f in essais if f.converged]
    if convergees:
        s, f = convergees[0]
    else:
        s, f = max(essais, key=lambda sf: sf[1].loglik if np.isfinite(sf[1].loglik) else -np.inf)
    return f, {"converged": bool(f.converged), "attempts": tentatives, "seed_used": s, "loglik": float(f.loglik)}



def rolling_filtered_regimes(returns: pd.Series, cfg: dict, checkpoint: str | Path | None = None,
                             checkpoint_every: int = 20, reprendre: bool = False,
                             progress=None, journal_path: str | Path | None = None) -> pd.DataFrame:
    """Boucle OOS complète. Renvoie, pour chaque date t où le signal existe, les probabilités FILTRÉES
    de tous les régimes, rangées par volatilité croissante : colonne rang_0 = le plus calme, dernière
    colonne = le plus volatil ('stress'). Le rang (et non le numéro du modèle) rend les colonnes
    comparables d'une ré-estimation à l'autre.
    Pour un calcul long :
      checkpoint       : fichier CSV où l'on sauvegarde le travail déjà fait (toutes les `checkpoint_every` ré-estimations) ;
      reprendre=True   : si le fichier existe, on repart de là (les blocs déjà calculés sont sautés ; comme chaque
                         ré-estimation est indépendante et à graine fixe, le résultat est identique à un calcul d'un seul tenant) ;
      progress         : fonction facultative progress(faits, total, secondes_ecoulees) appelée après chaque ré-estimation ;
      journal_path     : CSV d'audit (une ligne par ré-estimation : convergence, nombre de tentatives, graine retenue, loglik).
    Non-convergence : voir _estimer_robuste ; nombre de graines de secours = rolling.fallback_seeds (0 si absent)."""
    r, m = cfg["rolling"], cfg["model"]
    k = m["k_regimes"]
    cols = [f"rang_{i}" for i in range(k)]
    n, w, step = len(returns), r["window_length"], r["reestimation_every"]
    if n < w:
        raise ValueError(f"Série trop courte ({n}) pour window_length={w}")
    # positions (numéros de ligne) des dates où l'on ré-estime : w-1, w-1+step, w-1+2*step, ...
    refit_points = list(range(w - 1, n, step))
    if r["max_steps"] is not None:
        refit_points = refit_points[: r["max_steps"]]       # utile pour tester sur peu de dates
    out = {}
    journal = {}
    if reprendre and journal_path is not None and Path(journal_path).exists():
        journal = pd.read_csv(journal_path, index_col=0, parse_dates=True).to_dict(orient="index")
    fallback = int(r.get("fallback_seeds", 0))
    if reprendre and checkpoint is not None and Path(checkpoint).exists():
        deja = pd.read_csv(checkpoint, index_col=0, parse_dates=True)
        if list(deja.columns) != cols:
            raise ValueError("Le fichier de reprise n'a pas le même nombre de régimes (K) : supprime-le ou change de fichier.")
        out = {d: row.values for d, row in deja.iterrows()}
        log.info("Reprise : %d dates déjà calculées", len(out))

    def _sauver():
        if checkpoint is not None and out:
            pd.DataFrame.from_dict(out, orient="index", columns=cols).astype(float).sort_index().to_csv(checkpoint)
        if journal_path is not None and journal:
            pd.DataFrame.from_dict(journal, orient="index").sort_index().rename_axis("date_reestimation").to_csv(journal_path)

    debut, faits = time.time(), 0
    for t0 in refit_points:
        if returns.index[t0] in out:          # bloc déjà calculé (reprise)
            faits += 1
            continue
        def _bloc(t0=t0):
            """Calcule TOUT le bloc t0..t0+step-1 (estimation puis filtre quotidien). Le bloc est tout ou rien :
            s'il échoue en cours de route, aucune de ses dates n'est enregistrée (pas de bloc à moitié rempli)."""
            # fenêtre d'estimation : les w derniers points jusqu'à t0 (ou tout l'historique si 'expanding')
            lo0 = 0 if r["window_type"] == "expanding" else t0 - w + 1
            fr, info = _estimer_robuste(returns.iloc[lo0: t0 + 1], m, cfg["project"]["seed"], fallback)
            if not info["converged"]:   # on ne bloque pas la boucle, mais on garde la trace pour l'audit (J19-J20)
                log.warning("Non-convergence persistante (%d tentatives) à la ré-estimation du %s",
                            info["attempts"], returns.index[t0].date())
            ordre = regime_order(fr.params, m)        # du plus calme au plus volatil, valable pour CETTE estimation
            bloc = {}
            # jours t0 .. t0+step-1 : paramètres figés, filtre recalculé avec l'information disponible en t
            for t in range(t0, min(t0 + step, n)):
                lo = 0 if r["window_type"] == "expanding" else t - w + 1
                p = filtered_regimes_with_params(returns.iloc[lo: t + 1], m, fr.params)
                bloc[returns.index[t]] = p[ordre]
            return bloc, info

        try:
            bloc_ok, info_ok = _avec_reessais(_bloc, f"bloc du {returns.index[t0].date()}")
            out.update(bloc_ok)
            journal[returns.index[t0]] = info_ok
        except Exception as exc:   # un bloc qui échoue ne doit pas arrêter toute la boucle
            log.warning("Bloc du %s NON calculé : %s  (relancer avec --reprendre pour le refaire)",
                        returns.index[t0].date(), exc)
            gc.collect()
            continue
        gc.collect()               # libère la mémoire des objets statsmodels avant le bloc suivant
        faits += 1
        if progress is not None:
            progress(faits, len(refit_points), time.time() - debut)
        if checkpoint_every and faits % checkpoint_every == 0:
            _sauver()
    _sauver()
    return pd.DataFrame.from_dict(out, orient="index", columns=cols).astype(float).sort_index()


def rolling_filtered_probabilities(returns: pd.Series, cfg: dict) -> pd.Series:
    """P(stress) filtrée en temps réel (version simple, règle « stress seul »)."""
    return rolling_filtered_regimes(returns, cfg).iloc[:, -1].rename("p_stress")