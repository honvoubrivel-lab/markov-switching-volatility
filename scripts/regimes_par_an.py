"""Caractéristiques de chaque régime à une ré-estimation par année :
python scripts\\regimes_par_an.py [--annees 1998 2008 ...] [--reprendre] [--set clé=valeur ...]

Même fenêtre, mêmes graines et même rattrapage que la boucle OOS (rolling.py). Écrit regimes_par_an.csv (écrasé).
Sauvegarde après CHAQUE année : si Windows manque de mémoire, relancer avec --reprendre.
Sert à (1) voir si le régime « stress » est défini relativement à la fenêtre (volatilité du stress, année par année),
(2) justifier K=3 (volatilité, rendement, durée espérée, poids de chaque régime). Aucun signal n'est modifié."""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"                      # avant l'import de numpy : évite les allocations mémoire en parallèle
import argparse
import gc
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pandas as pd
from msproj.config import load_config
from msproj.data import load_prices, clean_prices
from msproj.returns import compute_returns, periods_per_year
from msproj.model import regime_order
from msproj.rolling import _estimer_robuste

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="config.yaml")
ap.add_argument("--set", action="append", default=[], metavar="clé=valeur")
ap.add_argument("--annees", nargs="*", type=int, default=None, help="restreint à ces années (essai rapide : --annees 1998)")
ap.add_argument("--reprendre", action="store_true", help="saute les années déjà présentes dans regimes_par_an.csv")
a = ap.parse_args()
cfg = load_config(a.config, a.set)
r, m = cfg["rolling"], cfg["model"]
out = Path(cfg["project"]["output_dir"])
fichier = out / "regimes_par_an.csv"
ppy = periods_per_year(cfg)
px, _ = clean_prices(load_prices(cfg), cfg)
actif = cfg["data"]["trading_asset"] if cfg["data"]["trading_asset"] in px.columns else px.columns[0]
y = compute_returns(px[actif], cfg["data"]["return_type"]).rename(actif)
w, step, k = r["window_length"], r["reestimation_every"], m["k_regimes"]

# première ré-estimation de chaque année civile
choisis, vus = [], set()
for t0 in range(w - 1, len(y), step):
    an = y.index[t0].year
    if an not in vus and (a.annees is None or an in a.annees):
        vus.add(an)
        choisis.append(t0)

lignes = []
if a.reprendre and fichier.exists():
    lignes = pd.read_csv(fichier).to_dict(orient="records")
deja = {str(l["date"]) for l in lignes}
print(f"{len(choisis)} ré-estimations au total, {len(deja)} déjà faites (fenêtre {w} j, K = {k})", flush=True)

for t0 in choisis:
    date = str(y.index[t0].date())
    if date in deja:
        continue
    lo = 0 if r["window_type"] == "expanding" else t0 - w + 1
    fenetre = y.iloc[lo: t0 + 1]
    fr, info = _estimer_robuste(fenetre, m, cfg["project"]["seed"], int(r.get("fallback_seeds", 0)))
    ordre = regime_order(fr.params, m)                        # du plus calme (rang_0) au plus volatil
    P = fr.transition                                         # P[i, j] = P(S_t = i | S_{t-1} = j)
    poids = fr.filtered[[f"regime_{i}" for i in ordre]].mean().values   # part des jours de la fenêtre (probas filtrées)
    ligne = {"date": date, "converge": info["converged"], "vol_fenetre_%": fenetre.std() * np.sqrt(ppy) * 100}
    for rang, i in enumerate(ordre):
        ligne[f"vol_rang{rang}_%"] = np.sqrt(fr.params[f"sigma2[{i}]"] * ppy) * 100
        ligne[f"moy_rang{rang}_%an"] = fr.params[f"const[{i}]"] * ppy * 100
        ligne[f"poids_rang{rang}_%"] = poids[rang] * 100
        ligne[f"duree_rang{rang}_j"] = 1.0 / (1.0 - P[i, i])
    lignes.append(ligne)
    pd.DataFrame(lignes).to_csv(fichier, index=False)         # sauvegarde après chaque année
    del fr
    gc.collect()                                              # libère la mémoire statsmodels avant l'année suivante
    print(f"{date} : vol fenêtre {ligne['vol_fenetre_%']:.1f} % | vol des régimes "
          + " / ".join(f"{ligne[f'vol_rang{q}_%']:.1f}" for q in range(k))
          + " % | poids " + " / ".join(f"{ligne[f'poids_rang{q}_%']:.0f}" for q in range(k)) + " %", flush=True)

print(f"\nÉcrit : {fichier}")
print("Contrôle d'échelle : la volatilité de la fenêtre doit être comprise entre celles du régime le plus calme et du plus volatil.")