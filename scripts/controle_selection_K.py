"""Contrôle de selection_K.csv : python scripts\\controle_selection_K.py [--journal K=fichier ...]

1) Compare, pour K=2 et K=3 aux mêmes dates, la vraisemblance de selection_K.csv à celle des journaux de la boucle OOS
   (même fenêtre, même modèle). Le maximum de vraisemblance est le MEILLEUR optimum trouvé : un écart signale une cellule
   restée sur un optimum local ou estimée avec une autre graine.
2) Recalcule AIC/BIC en gardant, pour chaque cellule, la meilleure vraisemblance connue, puis refait le résumé.
K=4 n'a qu'une estimation par cellule : sa vraisemblance ne peut pas être contrôlée ainsi (limite à déclarer).
Écrit selection_K_controlee.csv (écrasé)."""
import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pandas as pd
from msproj.config import load_config

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="config.yaml")
ap.add_argument("--journal", action="append", default=["3=journal_boucle_oos.csv", "2=journal_probas_oos_K2.csv"],
                metavar="K=fichier", help="journal OOS de chaque K contrôlable (dans output_dir)")
a = ap.parse_args()
cfg = load_config(a.config, [])
out = Path(cfg["project"]["output_dir"])
kref = int(cfg["model"]["k_regimes"])
s = pd.read_csv(out / "selection_K.csv")
s["date"] = pd.to_datetime(s["date"])
s["loglik_oos"], s["seed_oos"] = np.nan, np.nan
for item in dict(x.split("=", 1) for x in a.journal).items():
    k, nom = int(item[0]), item[1]
    j = pd.read_csv(out / nom, index_col=0, parse_dates=True)
    m = s["K"] == k
    s.loc[m, "loglik_oos"] = s.loc[m, "date"].map(j["loglik"]).values
    s.loc[m, "seed_oos"] = s.loc[m, "date"].map(j["seed_used"]).values
s["ecart"] = s["loglik"] - s["loglik_oos"]
s["loglik_best"] = s[["loglik", "loglik_oos"]].max(axis=1)            # NaN ignoré (K=4 : une seule estimation)
s["aic_c"] = -2 * s["loglik_best"] + 2 * s["n_param"]
s["bic_c"] = -2 * s["loglik_best"] + s["n_param"] * np.log(s["n_obs"])

diff = s[s["ecart"].abs() > 0.5]
print(f"{int(s['loglik_oos'].notna().sum())} cellules (K contrôlables) comparées aux journaux OOS ; "
      f"{len(diff)} avec un écart de vraisemblance > 0,5 :")
if len(diff):
    print(diff[["date", "K", "loglik", "loglik_oos", "seed_oos", "ecart"]].round(2).to_string(index=False))
    print("(écart < 0 : la cellule de selection_K.csv était sur un moins bon optimum que la boucle OOS)")
else:
    print("Aucun écart : les cellules de selection_K.csv sont identiques à celles de la boucle OOS.")

ok = s.groupby("date")["converge"].all()
d = s[s["date"].isin(ok[ok].index)]
aic = d.pivot(index="date", columns="K", values="aic_c")
bic = d.pivot(index="date", columns="K", values="bic_c")
lignes = []
for k in sorted(aic.columns):
    lignes.append({"K": k, "gagne AIC": int((aic.idxmin(axis=1) == k).sum()), "gagne BIC": int((bic.idxmin(axis=1) == k).sum()),
                   f"ΔBIC moyen vs K={kref}": round((bic[k] - bic[kref]).mean(), 1),
                   f"ΔBIC médian vs K={kref}": round((bic[k] - bic[kref]).median(), 1),
                   f"fenêtres où K={kref} bat ce K (BIC)": int((bic[kref] < bic[k]).sum()) if k != kref else np.nan})
print(f"\nRésumé corrigé (meilleure vraisemblance connue par cellule ; {len(bic)} dates) :")
print(pd.DataFrame(lignes).to_string(index=False))
s.to_csv(out / "selection_K_controlee.csv", index=False)
print(f"\nÉcrit : {out / 'selection_K_controlee.csv'}")