"""Extension « cible de volatilité » : python scripts\\extension_cible_vol.py [--probas f] [--parametres f] [--sans-bootstrap] [--sans-sensibilites] [--set clé=valeur ...]

Lit les probabilités filtrées et les paramètres déjà calculés (aucune estimation), prévoit la variance de demain par Markov-switching,
EWMA et vol 20 j, en déduit une exposition progressive w = min(1 ; cible / vol prévue) et compare : qualité de prévision (QLIKE,
Diebold-Mariano HAC), performance nette, ciblage de la volatilité, sensibilités déclarées. Protocole : docs/extension_cible_vol.md.
Écrit TOUJOURS (écrasés, jamais dupliqués) dans output_dir :
  cible_vol_performance.csv, cible_vol_annuel.csv, cible_vol_calibration.csv, cible_vol_tests.csv,
  cible_vol_bootstrap.csv, cible_vol_sensibilites.csv, cible_vol_previsions.csv
Aucune figure."""
import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import pandas as pd
from msproj.cible_vol import charger_entrees, executer
from msproj.config import load_config

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="config.yaml")
ap.add_argument("--set", action="append", default=[], metavar="clé=valeur")
ap.add_argument("--probas", default="probas_oos_filtrees.csv", help="probabilités filtrées OOS (dans output_dir)")
ap.add_argument("--parametres", default=None, help="paramètres des ré-estimations (défaut : parametres_oos_K<K>.csv)")
ap.add_argument("--sans-bootstrap", action="store_true", help="saute le bootstrap apparié (plus rapide)")
ap.add_argument("--sans-sensibilites", action="store_true", help="saute les sensibilités")
ap.add_argument("--suffixe", default="", help="suffixe des fichiers de sortie (ex. _essai) pour ne rien écraser")
a = ap.parse_args()
cfg = load_config(a.config, a.set)
out_dir = Path(cfg["project"]["output_dir"])
ext = cfg["extension_cible_vol"]
param_f = a.parametres or f"parametres_oos_K{cfg['model']['k_regimes']}.csv"

ret, regimes, params, partiel = charger_entrees(cfg, a.probas, param_f)
if partiel:
    print(f"!!! VERSION PARTIELLE : signaux jusqu'au {regimes.index[-1].date()} seulement (données jusqu'au {ret.index[-1].date()}).\n"
          "!!! Sert à vérifier que la chaîne fonctionne. NE PAS interpréter les résultats.\n")
res = executer(ret, regimes, params, cfg, bootstrap=not a.sans_bootstrap, sensibilites=not a.sans_sensibilites)
idx = res["idx"]
print(f"Période d'évaluation : {idx[0].date()} -> {idx[-1].date()} ({len(idx)} jours) ; cible {ext['cible']:.0%}, plafond {ext['plafond']:.0%}, "
      f"bande {ext['bande']*100:.0f} pts, coût {cfg['strategy']['transaction_cost_bp']} pb, délai {cfg['strategy']['delay']} j")
print(f"B&H mélangé au T-bill : poids constant {res['poids_calibre']:.1%} calibré APRÈS COUP (référence descriptive)\n")

t = res["table"].copy()
aff = t.drop(columns=["n_obs"]).copy()
for c in ("ann_return_geo", "ann_vol", "max_drawdown", "expo_moyenne", "cout_annuel", "ecart_cible_moyen"):
    aff[c] = (t[c] * 100).round(2).astype(str) + " %"
for c in ("sharpe", "changements_par_an", "rotation_annuelle"):
    aff[c] = t[c].round(2)
aff["annees_vol_sup_seuil"] = t["annees_vol_sup_seuil"].astype(int).astype(str) + " / " + t["n_annees"].astype(int).astype(str)
print("Performance nette et ciblage de la volatilité :\n", aff.drop(columns=["n_annees"]).to_string(), "\n")

print("Qualité de la prévision (calibration : écart-type de r / racine(v), attendu proche de 1) :\n", res["calibration"].round(4).to_string(), "\n")
tt = res["tests"].copy()
print("Test principal : QLIKE, Diebold-Mariano HAC (différence < 0 : Markov meilleur), deux tests au seuil de "
      f"{ext['seuil_test']:.1%} :\n", tt[["comparaison", "moyenne", "stat", "p", "significatif", "meilleur"]].to_string(
          index=False, formatters={"moyenne": "{:.5f}".format, "stat": "{:.3f}".format, "p": "{:.2e}".format}), "\n")
if "bootstrap" in res:
    b = res["bootstrap"]
    print("Bootstrap apparié (Markov-cible moins le comparateur ; descriptif, sans correction de multiplicité) :")
    print(b.to_string(index=False, formatters={c: "{:.4f}".format for c in ("difference", "ic_bas", "ic_haut")} | {"p": "{:.4f}".format}), "\n")
if "sensibilites" in res:
    sens = res["sensibilites"]
    ordre_v = list(dict.fromkeys(sens["variante"]))
    for col, titre in (("ann_vol", "volatilité réalisée"), ("sharpe", "Sharpe net"), ("rotation_annuelle", "rotation annuelle")):
        print(f"Sensibilités déclarées (une à la fois) : {titre}")
        print(sens.pivot(index="variante", columns="strategie", values=col).loc[ordre_v].round(4).to_string(), "\n")

t.to_csv(out_dir / f"cible_vol_performance{a.suffixe}.csv")
res["annuel"].to_csv(out_dir / f"cible_vol_annuel{a.suffixe}.csv")
res["calibration"].to_csv(out_dir / f"cible_vol_calibration{a.suffixe}.csv")
tt.to_csv(out_dir / f"cible_vol_tests{a.suffixe}.csv", index=False)
if "bootstrap" in res:
    res["bootstrap"].to_csv(out_dir / f"cible_vol_bootstrap{a.suffixe}.csv", index=False)
if "sensibilites" in res:
    res["sensibilites"].to_csv(out_dir / f"cible_vol_sensibilites{a.suffixe}.csv", index=False)
pd.concat({"variance_prevue_quotidienne": res["previsions"][["markov", "ewma", "volcourte"]],
           "pi_suivant": res["previsions"].filter(like="pi_suiv_"),
           "w_star": res["w_star"]}, axis=1).to_csv(out_dir / f"cible_vol_previsions{a.suffixe}.csv")
print("Fichiers écrits dans", out_dir)