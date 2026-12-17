"""Sauvegarde des paramètres de chaque ré-estimation OOS :
python scripts\\sauver_parametres_oos.py [--essai N] [--reprendre] [--un-thread] [--set clé=valeur ...]

Pourquoi : la boucle OOS n'a gardé que les probabilités filtrées. L'extension « cible de volatilité » a aussi besoin, à chaque
date, des moyennes, des variances et de la matrice de transition des régimes (pour prévoir la variance de demain).
Ce script REFAIT exactement les mêmes estimations (mêmes fenêtres, même graine, mêmes graines de secours : il appelle la même
fonction _estimer_robuste que la boucle) et enregistre les paramètres. Il ne modifie ni les probabilités ni le journal existants.
Écrit parametres_oos_K<K>.csv (une ligne par ré-estimation), sauvegardé régulièrement : après un arrêt, relancer avec --reprendre.

Colonnes : date_reestimation, converged, attempts, seed_used, loglik ;
  ordre_<rang>  = numéro, dans le modèle statsmodels, du régime de rang <rang> (0 = le plus calme) ;
  theta__<nom>  = vecteur de paramètres BRUT de statsmodels (sert à re-filtrer exactement comme la boucle) ;
  puis, en ordre de RANG (celui des colonnes rang_0... du fichier de probabilités) :
  mu_<a>, sigma2_<a>, p_<a>_<b> = P(S_t = rang a | S_{t-1} = rang b) (chaque colonne b somme à 1)."""
import os
import sys
if "--un-thread" in sys.argv:        # un seul thread BLAS : évite les erreurs mémoire d'OpenBLAS (à fixer AVANT l'import de numpy)
    for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[_v] = "1"
import argparse
import gc
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pandas as pd
from msproj.config import load_config
from msproj.data import load_prices, clean_prices
from msproj.returns import compute_returns
from msproj.model import regime_order
from msproj.rolling import _estimer_robuste, _avec_reessais

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="config.yaml")
ap.add_argument("--set", action="append", default=[], metavar="clé=valeur")
ap.add_argument("--essai", type=int, default=None, metavar="N", help="ne calcule que N ré-estimations, mesure le temps et projette la durée totale")
ap.add_argument("--reprendre", action="store_true", help="repart du fichier de sauvegarde")
ap.add_argument("--un-thread", action="store_true", help="un seul thread BLAS")
ap.add_argument("--journal", default="journal_boucle_oos.csv", help="journal de la boucle OOS de référence (dans output_dir)")
ap.add_argument("--sortie", default=None, help="nom du CSV de sortie (défaut : parametres_oos_K<K>.csv)")
a = ap.parse_args()
cfg = load_config(a.config, a.set)
r, m = cfg["rolling"], cfg["model"]
k = int(m["k_regimes"])
out = Path(cfg["project"]["output_dir"])
out.mkdir(parents=True, exist_ok=True)
fichier = out / (a.sortie or (f"parametres_oos_K{k}_essai.csv" if a.essai else f"parametres_oos_K{k}.csv"))

px, _ = clean_prices(load_prices(cfg), cfg)
actif = cfg["data"]["trading_asset"] if cfg["data"]["trading_asset"] in px.columns else px.columns[0]
y = compute_returns(px[actif], cfg["data"]["return_type"]).rename(actif)
w, step = r["window_length"], r["reestimation_every"]
points = list(range(w - 1, len(y), step))                     # mêmes dates de ré-estimation que la boucle OOS
if r["max_steps"] is not None:
    points = points[: r["max_steps"]]
if a.essai:
    points = points[: a.essai]
fallback = int(r.get("fallback_seeds", 0))


def ligne_bloc(t0: int) -> dict:
    """Estime le modèle à la date t0 (comme la boucle OOS) et renvoie une ligne de paramètres."""
    lo = 0 if r["window_type"] == "expanding" else t0 - w + 1
    fr, info = _estimer_robuste(y.iloc[lo: t0 + 1], m, cfg["project"]["seed"], fallback)
    ordre = regime_order(fr.params, m)                        # du plus calme (rang 0) au plus volatil
    P = np.asarray(fr.transition)[np.ix_(ordre, ordre)]       # P[a, b] = P(S_t = rang a | S_{t-1} = rang b)
    ligne = {"date_reestimation": y.index[t0], "converged": info["converged"], "attempts": info["attempts"],
             "seed_used": info["seed_used"], "loglik": info["loglik"]}
    for rang, i in enumerate(ordre):
        ligne[f"ordre_{rang}"] = int(i)
    for nom, val in fr.params.items():
        ligne[f"theta__{nom}"] = float(val)
    for rang, i in enumerate(ordre):
        ligne[f"mu_{rang}"] = float(fr.params[f"const[{i}]"])
        ligne[f"sigma2_{rang}"] = float(fr.params[f"sigma2[{i}]"])
    for col in range(k):
        for lig in range(k):
            ligne[f"p_{lig}_{col}"] = float(P[lig, col])
    return ligne


def sauver(lignes):
    pd.DataFrame(lignes).sort_values("date_reestimation").to_csv(fichier, index=False)


lignes = []
if a.reprendre and fichier.exists():
    lignes = pd.read_csv(fichier, parse_dates=["date_reestimation"], float_precision="round_trip").to_dict(orient="records")
deja = {pd.Timestamp(l["date_reestimation"]) for l in lignes}
print(f"Actif {actif} : K = {k}, fenêtre {w} j ({r['window_type']}), ré-estimation tous les {step} j")
print(f"{len(points)} ré-estimations à faire, {len(deja)} déjà présentes dans {fichier.name}", flush=True)

debut, calcules, faits = time.time(), 0, 0
for t0 in points:
    date = y.index[t0]
    if date in deja:
        faits += 1
        continue
    try:
        lignes.append(_avec_reessais(lambda t0=t0: ligne_bloc(t0), f"paramètres du {date.date()}"))
    except Exception as exc:                                    # un bloc qui échoue n'arrête pas tout : --reprendre le refera
        print(f"!!! Bloc du {date.date()} NON calculé : {exc}  (relancer avec --reprendre)", flush=True)
        gc.collect()
        continue
    gc.collect()
    calcules += 1
    faits += 1
    if calcules % 10 == 0:
        sauver(lignes)
        ecoule = time.time() - debut
        print(f"  {faits}/{len(points)}  écoulé {ecoule/60:.1f} min  reste ~{ecoule/calcules*(len(points)-faits)/60:.1f} min", flush=True)
sauver(lignes)
duree = time.time() - debut
print(f"\nTerminé en {duree/60:.1f} min : {len(lignes)} ré-estimations enregistrées dans {fichier}")
if a.essai and calcules:
    print(f"Temps par ré-estimation : {duree/calcules:.1f} s -> boucle complète ({len(range(w - 1, len(y), step))}) ≈ "
          f"{duree/calcules*len(range(w - 1, len(y), step))/3600:.1f} h")
if len(lignes) < len(points):
    print(f"!!! {len(points) - len(lignes)} bloc(s) manquant(s) : relancer avec --reprendre")

# comparaison avec le journal de la boucle OOS : mêmes estimations ?
jf = out / a.journal
if jf.exists() and lignes:
    j = pd.read_csv(jf, index_col=0, parse_dates=True, float_precision="round_trip")
    d = pd.DataFrame(lignes).set_index("date_reestimation").sort_index()
    commun = d.index.intersection(j.index)
    ecart = (d.loc[commun, "loglik"] - j.loc[commun, "loglik"]).abs()
    graines = int(((d.loc[commun, "seed_used"] == j.loc[commun, "seed_used"]) & (d.loc[commun, "attempts"] == j.loc[commun, "attempts"])).sum())
    conv = int((d.loc[commun, "converged"].astype(bool) == j.loc[commun, "converged"].astype(bool)).sum())
    print(f"\nComparaison avec {jf.name} sur {len(commun)} ré-estimations :")
    print(f"  écart max de log-vraisemblance : {ecart.max():.2e}")
    print(f"  mêmes graines et mêmes tentatives : {graines}/{len(commun)} ; même statut de convergence : {conv}/{len(commun)}")
    ok = ecart.max() < 1e-6 and graines == len(commun) and conv == len(commun)
    print("[OK]    les estimations refaites sont celles de la boucle OOS" if ok else
          "[ÉCHEC] les estimations refaites diffèrent de la boucle OOS : ne pas poursuivre, me montrer cette sortie")