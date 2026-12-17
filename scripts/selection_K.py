"""Sélection de K : python scripts\\selection_K.py [--annees 1998 ...] [--reprendre] [--set clé=valeur ...]

À chaque date retenue, les K candidats sont estimés sur EXACTEMENT la même fenêtre (mêmes observations, même graine,
mêmes graines de secours, mêmes réglages de l'optimiseur) : vraisemblances, AIC et BIC sont donc comparables.
Si statsmodels plante (régime dégénéré dans l'étape EM), on retente avec d'autres graines ; si tout échoue, l'échec est
enregistré (colonne erreur) et la date est exclue de la comparaison AIC/BIC pour TOUS les K.
Sauvegarde après CHAQUE estimation (selection_K.csv) : si Windows manque de mémoire, relancer avec --reprendre."""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"                      # avant l'import de numpy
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
from msproj.rolling import _estimer_robuste

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="config.yaml")
ap.add_argument("--set", action="append", default=[], metavar="clé=valeur")
ap.add_argument("--annees", nargs="*", type=int, default=None, help="restreint à ces années (essai rapide : --annees 1998)")
ap.add_argument("--reprendre", action="store_true", help="saute les couples (date, K) déjà dans selection_K.csv")
a = ap.parse_args()
cfg = load_config(a.config, a.set)
r, m, sk = cfg["rolling"], cfg["model"], cfg["selection_k"]
out = Path(cfg["project"]["output_dir"])
fichier = out / "selection_K.csv"
ppy = periods_per_year(cfg)
ks = [int(k) for k in sk["k_candidats"]]
kref = int(m["k_regimes"])
fallback = int(r.get("fallback_seeds", 0))
px, _ = clean_prices(load_prices(cfg), cfg)
actif = cfg["data"]["trading_asset"] if cfg["data"]["trading_asset"] in px.columns else px.columns[0]
y = compute_returns(px[actif], cfg["data"]["return_type"]).rename(actif)
w, step = r["window_length"], r["reestimation_every"]


def estimer_ou_echec(fenetre, mk, seed, fallback):
    """Estime le modèle. Si statsmodels plante (ex. « Could not untransform parameters » : l'étape EM produit une
    probabilité de transition exactement égale à 0 ou 1, donc un régime dégénéré), on retente avec d'autres graines
    de départ (seed + 10*i ; la graine de base i = 0 est celle de la boucle OOS).
    Renvoie (estimation, infos, message d'erreur) ; estimation = None si toutes les tentatives échouent."""
    erreur = ""
    for i in range(fallback + 1):
        try:
            fr, info = _estimer_robuste(fenetre, mk, seed + 10 * i, fallback)
            return fr, info, ""
        except (ValueError, np.linalg.LinAlgError, FloatingPointError) as exc:
            erreur = f"{type(exc).__name__}: {exc}"
    return None, {"converged": False, "attempts": fallback + 1}, erreur


points = list(range(w - 1, len(y), step))                      # mêmes dates de ré-estimation que la boucle OOS
if sk.get("un_sur"):
    choisis = points[:: int(sk["un_sur"])]
else:
    choisis, vus = [], set()
    for t0 in points:
        an = y.index[t0].year
        if an not in vus:
            vus.add(an)
            choisis.append(t0)
if a.annees:
    choisis = [t0 for t0 in choisis if y.index[t0].year in a.annees]

lignes = pd.read_csv(fichier).to_dict(orient="records") if (a.reprendre and fichier.exists()) else []
deja = {(str(l["date"]), int(l["K"])) for l in lignes}
print(f"{len(choisis)} dates x {len(ks)} valeurs de K ; {len(deja)} estimations déjà faites (fenêtre {w} j)", flush=True)

for t0 in choisis:
    date = str(y.index[t0].date())
    lo = 0 if r["window_type"] == "expanding" else t0 - w + 1
    fenetre = y.iloc[lo: t0 + 1]                               # la MÊME fenêtre pour tous les K
    for k in ks:
        if (date, k) in deja:
            continue
        fr, info, erreur = estimer_ou_echec(fenetre, {**m, "k_regimes": k}, cfg["project"]["seed"], fallback)
        n = len(fenetre)
        if fr is None:
            ligne = {"date": date, "K": k, "converge": False, "tentatives": info["attempts"], "loglik": np.nan,
                     "n_param": np.nan, "n_obs": n, "aic": np.nan, "bic": np.nan, "poids_min_%": np.nan,
                     "duree_min_j": np.nan, "vol_min_%": np.nan, "vol_max_%": np.nan, "erreur": erreur}
            print(f"{date} K={k} : ÉCHEC de l'estimation ({erreur})", flush=True)
        else:
            P = fr.transition
            poids = fr.filtered[[f"regime_{i}" for i in range(k)]].mean().values
            vols = [np.sqrt(fr.params[f"sigma2[{i}]"] * ppy) * 100 for i in range(k)]
            n_par = len(fr.params)
            durees = [1.0 / (1.0 - P[i, i]) if P[i, i] < 1 else np.inf for i in range(k)]
            ligne = {"date": date, "K": k, "converge": info["converged"], "tentatives": info["attempts"],
                     "loglik": fr.loglik, "n_param": n_par, "n_obs": n,
                     "aic": -2 * fr.loglik + 2 * n_par, "bic": -2 * fr.loglik + n_par * np.log(n),
                     "poids_min_%": poids.min() * 100, "duree_min_j": min(durees),
                     "vol_min_%": min(vols), "vol_max_%": max(vols), "erreur": ""}
            print(f"{date} K={k} : convergé={ligne['converge']} loglik={ligne['loglik']:.1f} BIC={ligne['bic']:.1f} "
                  f"poids min={ligne['poids_min_%']:.1f} % durée min={ligne['duree_min_j']:.1f} j", flush=True)
        lignes.append(ligne)
        pd.DataFrame(lignes).to_csv(fichier, index=False)      # sauvegarde après chaque estimation
        del fr
        gc.collect()

df = pd.DataFrame(lignes)
if "erreur" not in df.columns:
    df["erreur"] = ""
df["erreur"] = df["erreur"].fillna("")
cnt = df.groupby("date")["K"].count()
complets = cnt[cnt == len(ks)].index
d = df[df["date"].isin(complets)]
ok = d.groupby("date")["converge"].all()
dates_ok = ok[ok].index
print(f"\n{len(complets)} dates complètes, dont {len(dates_ok)} où TOUS les K ont convergé "
      f"(seules ces dates servent aux comparaisons AIC/BIC ; les autres sont exclues pour tous les K).")
dd = d[d["date"].isin(dates_ok)]
if dd.empty:
    sys.exit("Aucune date exploitable pour l'instant.")
aic = dd.pivot(index="date", columns="K", values="aic")
bic = dd.pivot(index="date", columns="K", values="bic")
g_aic, g_bic = aic.idxmin(axis=1).value_counts(), bic.idxmin(axis=1).value_counts()
res = []
for k in ks:
    s = df[df["K"] == k]
    res.append({"K": k, "estimations": len(s), "convergées %": round(s["converge"].mean() * 100, 1),
                "échecs d'estimation": int((s["erreur"] != "").sum()),
                "gagne AIC": int(g_aic.get(k, 0)), "gagne BIC": int(g_bic.get(k, 0)),
                f"ΔAIC moyen vs K={kref}": round((aic[k] - aic[kref]).mean(), 1) if kref in aic.columns else np.nan,
                f"ΔBIC moyen vs K={kref}": round((bic[k] - bic[kref]).mean(), 1) if kref in bic.columns else np.nan,
                "poids min médian %": round(s["poids_min_%"].median(), 1),
                "fenêtres avec un régime < 5 %": int((s["poids_min_%"] < 5).sum()),
                "durée min médiane j": round(s["duree_min_j"].median(), 1)})
print(pd.DataFrame(res).to_string(index=False))
print("\nLecture : un ΔAIC / ΔBIC NÉGATIF signifie que ce K est préféré à K de référence. Le critère de sélection ne remplace pas "
      "l'interprétabilité ni la stabilité (colonnes poids min et durée min). K=3 reste figé : on ne le change pas d'après la performance OOS.")
print(f"Écrit : {fichier}")