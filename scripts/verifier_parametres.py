"""Preuve que les paramètres sauvegardés produisent les probabilités OOS :
python scripts\\verifier_parametres.py [--parametres f] [--echantillon N] [--tol 1e-6]

Pour chaque ré-estimation (ou un échantillon régulier de N), on refait le calcul de la boucle OOS à partir du vecteur de
paramètres sauvegardé : filtre quotidien sur la fenêtre glissante, régimes rangés par variance. Les probabilités obtenues
doivent coïncider avec probas_oos_filtrees.csv. Contrôles structurels en plus : colonnes de P qui somment à 1, variances > 0,
paramètres de rang cohérents avec le vecteur brut et avec la matrice de transition recalculée par statsmodels."""
import os
import sys
if "--un-thread" in sys.argv:
    for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[_v] = "1"
import argparse
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pandas as pd
from msproj.config import load_config
from msproj.data import load_prices, clean_prices
from msproj.returns import compute_returns
from msproj.model import filtered_regimes_with_params, _build

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="config.yaml")
ap.add_argument("--set", action="append", default=[], metavar="clé=valeur")
ap.add_argument("--parametres", default=None, help="CSV des paramètres (défaut : parametres_oos_K<K>.csv)")
ap.add_argument("--probas", default="probas_oos_filtrees.csv")
ap.add_argument("--echantillon", type=int, default=None, metavar="N", help="ne vérifie que N ré-estimations réparties régulièrement")
ap.add_argument("--tol", type=float, default=1e-6)
ap.add_argument("--un-thread", action="store_true")
a = ap.parse_args()
cfg = load_config(a.config, a.set)
r, m = cfg["rolling"], cfg["model"]
k = int(m["k_regimes"])
out = Path(cfg["project"]["output_dir"])
bilan = []


def verifier(nom, ok, detail=""):
    bilan.append(bool(ok))
    print("[OK]    " if ok else "[ÉCHEC] ", nom, detail, flush=True)


px, _ = clean_prices(load_prices(cfg), cfg)
actif = cfg["data"]["trading_asset"] if cfg["data"]["trading_asset"] in px.columns else px.columns[0]
y = compute_returns(px[actif], cfg["data"]["return_type"]).rename(actif)
w, step, n = r["window_length"], r["reestimation_every"], len(y)
fp = out / (a.parametres or f"parametres_oos_K{k}.csv")
if not fp.exists():
    sys.exit(f"Fichier manquant : {fp}. Lancer d'abord scripts\\sauver_parametres_oos.py")
P_df = pd.read_csv(fp, parse_dates=["date_reestimation"], float_precision="round_trip").sort_values("date_reestimation").reset_index(drop=True)
probas = pd.read_csv(out / a.probas, index_col=0, parse_dates=True, float_precision="round_trip")
noms = [c[len("theta__"):] for c in P_df.columns if c.startswith("theta__")]
cols_theta = [f"theta__{x}" for x in noms]

attendues = list(range(w - 1, n, step))
if r["max_steps"] is not None:
    attendues = attendues[: r["max_steps"]]
dates_att = y.index[attendues]
print(f"Fichier {fp.name} : {len(P_df)} ré-estimations ; probabilités {a.probas} : {len(probas)} dates")
verifier("dates de ré-estimation attendues (fenêtre et pas de la config)", P_df["date_reestimation"].isin(dates_att).all())
if len(P_df) == len(attendues):
    verifier("aucune ré-estimation manquante", True, f"({len(attendues)})")
else:
    print(f"Fichier partiel : {len(P_df)} blocs sur {len(attendues)} (normal pour un essai)")

blocs = np.arange(len(P_df))
if a.echantillon and a.echantillon < len(P_df):
    blocs = np.unique(np.linspace(0, len(P_df) - 1, a.echantillon).astype(int))
ecarts_bloc, struct_ko, jours, manquants, pm_non_verifie = {}, 0, 0, 0, False
for c, b in enumerate(blocs):
    row = P_df.iloc[b]
    date0 = row["date_reestimation"]
    t0 = y.index.get_loc(date0)
    lo0 = 0 if r["window_type"] == "expanding" else t0 - w + 1
    ordre = [int(row[f"ordre_{q}"]) for q in range(k)]
    theta = pd.Series(row[cols_theta].astype(float).values, index=noms)
    mu = np.array([row[f"mu_{q}"] for q in range(k)], dtype=float)
    s2 = np.array([row[f"sigma2_{q}"] for q in range(k)], dtype=float)
    P = np.array([[row[f"p_{lig}_{col}"] for col in range(k)] for lig in range(k)], dtype=float)
    ok = (np.allclose(P.sum(axis=0), 1.0, atol=1e-9) and (s2 > 0).all()
          and np.allclose(mu, [theta[f"const[{i}]"] for i in ordre], rtol=1e-12, atol=0)
          and np.allclose(s2, [theta[f"sigma2[{i}]"] for i in ordre], rtol=1e-12, atol=0))
    try:                                                       # matrice de transition recalculée par statsmodels lui-même
        Pm = np.asarray(_build(y.iloc[lo0: t0 + 1], m).regime_transition_matrix(theta))[:, :, 0][np.ix_(ordre, ordre)]
        ok = ok and np.allclose(Pm, P, atol=1e-12)
    except AttributeError:
        pm_non_verifie = True
    struct_ko += 0 if ok else 1
    pire = 0.0
    for t in range(t0, min(t0 + step, n)):
        if y.index[t] not in probas.index:
            manquants += 1
            continue
        lo = 0 if r["window_type"] == "expanding" else t - w + 1
        p = filtered_regimes_with_params(y.iloc[lo: t + 1], m, theta)[ordre]
        pire = max(pire, float(np.abs(p - probas.loc[y.index[t]].values).max()))
        jours += 1
    ecarts_bloc[date0.date()] = pire
    if (c + 1) % 25 == 0 or c + 1 == len(blocs):
        print(f"  {c + 1}/{len(blocs)} blocs vérifiés, écart max courant {max(ecarts_bloc.values()):.2e}", flush=True)

pires = sorted(ecarts_bloc.items(), key=lambda kv: -kv[1])[:3]
ecart_max = max(ecarts_bloc.values())
print(f"\n{len(blocs)} blocs vérifiés, {jours} jours re-filtrés ; les 3 pires blocs : {[(str(d), f'{e:.1e}') for d, e in pires]}")
verifier("contrôles structurels (P : colonnes = 1, variances > 0, paramètres de rang = vecteur brut = statsmodels)", struct_ko == 0,
         f"({struct_ko} bloc(s) en défaut)" + (" ; transition statsmodels non vérifiée (méthode absente)" if pm_non_verifie else ""))
verifier("aucune date de probabilité manquante", manquants == 0, f"({manquants})")
verifier(f"probabilités re-filtrées = {a.probas} (tolérance {a.tol:g})", ecart_max < a.tol, f"(écart max {ecart_max:.2e})")
print(f"\nBilan : {sum(bilan)} contrôles réussis sur {len(bilan)}.")