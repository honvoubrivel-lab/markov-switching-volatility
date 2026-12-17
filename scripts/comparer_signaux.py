"""Comparaison APPARIÉE de deux jeux de signaux (ex. K=3 contre K=2) :
python scripts\\comparer_signaux.py --probas-b probas_oos_K2.csv [--probas-a ...] [--nom-a "K=3"] [--nom-b "K=2"] [--set ...]

Les deux jeux sont évalués avec la même config (délai, coût, seuil, taux sans risque) puis restreints aux dates
COMMUNES. Contrôles : mêmes dates, et rendements du naïf et du buy and hold identiques (sinon la comparaison n'est pas valable).
Test : bootstrap par blocs apparié (mêmes dates rééchantillonnées pour A et B) + Diebold-Mariano HAC sur le différentiel net."""
import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pandas as pd
from msproj.config import load_config
from msproj.data import load_prices, clean_prices
from msproj.returns import compute_returns, periods_per_year, risk_free_series
from msproj.evaluation import evaluer
from msproj.inference import bootstrap_difference, dm_hac

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="config.yaml")
ap.add_argument("--set", action="append", default=[], metavar="clé=valeur")
ap.add_argument("--probas-a", default="probas_oos_filtrees.csv")
ap.add_argument("--probas-b", required=True)
ap.add_argument("--nom-a", default="A (base)")
ap.add_argument("--nom-b", default="B")
ap.add_argument("--suffixe", default="")
a = ap.parse_args()
cfg = load_config(a.config, a.set)
inf = cfg["inference"]
out = Path(cfg["project"]["output_dir"])
ppy = periods_per_year(cfg)


def charger(nom):
    f = out / nom
    if not f.exists():
        sys.exit(f"Fichier manquant : {f}")
    return pd.read_csv(f, index_col=0, parse_dates=True)


def controle(ok, texte):
    print("[OK]    " if ok else "[ÉCHEC] ", texte)
    return ok


reg_a, reg_b = charger(a.probas_a), charger(a.probas_b)
px, _ = clean_prices(load_prices(cfg), cfg)
actif = cfg["data"]["trading_asset"] if cfg["data"]["trading_asset"] in px.columns else px.columns[0]
ret = compute_returns(px[actif], cfg["data"]["return_type"]).rename(actif)
r_simple = np.expm1(ret) if cfg["data"]["return_type"] == "log" else ret
ra, rb = evaluer(ret, reg_a, cfg), evaluer(ret, reg_b, cfg)
na, nb = ra["net"], rb["net"]
communs = na.index.intersection(nb.index)
print(f"Dates d'évaluation : {a.nom_a} {len(na)} ({na.index[0].date()} -> {na.index[-1].date()}) | "
      f"{a.nom_b} {len(nb)} ({nb.index[0].date()} -> {nb.index[-1].date()}) | communes {len(communs)}")
if not controle(len(communs) == len(na) == len(nb), "mêmes dates d'évaluation pour A et B"):
    sys.exit("Comparaison NON valable : les deux jeux de signaux n'ont pas les mêmes dates. "
             "Compléter le calcul (lancer_boucle_oos.py --reprendre) avant de comparer.")
na, nb = na.loc[communs], nb.loc[communs]
ea, eb = ra["exposure"].loc[communs], rb["exposure"].loc[communs]
for k in ("naive", "buy_hold"):
    if not controle(np.allclose(na[k].values, nb[k].values), f"{k} : rendements nets identiques dans A et B (même environnement)"):
        sys.exit("Comparaison NON valable : l'environnement n'est pas le même des deux côtés.")
rf = risk_free_series(cfg, r_simple.index).reindex(communs).values

bs = bootstrap_difference(na["markov"].values, nb["markov"].values, rf, ppy, inf["block_length"], inf["n_boot"],
                          cfg["project"]["seed"], inf["ci_level"], inf.get("chunk", 250))
dm = dm_hac((na["markov"] - nb["markov"]).values, inf.get("hac_lags"))
UNITES = {"sharpe": 1.0, "vol": 100.0, "rend_geo": 100.0}
print(f"\n--- {a.nom_a}  MOINS  {a.nom_b} (stratégie Markov, net de coûts, {len(communs)} jours communs) ---")
lignes = []
for k, u in UNITES.items():
    r = bs[k]
    print(f"{k:9s}: A = {r['obs_a']*u:7.2f}  B = {r['obs_b']*u:7.2f}  écart = {r['obs']*u:+7.2f}  "
          f"IC [{r['ic_bas']*u:+.2f} ; {r['ic_haut']*u:+.2f}]  p = {r['p']:.4f}")
    lignes.append({"statistique": k, "A": r["obs_a"], "B": r["obs_b"], "ecart": r["obs"],
                   "ic_bas": r["ic_bas"], "ic_haut": r["ic_haut"], "p": r["p"]})
print(f"Diebold-Mariano HAC ({dm['lags']} retards) : écart moyen annualisé = {dm['moyenne']*ppy*100:+.2f} %, "
      f"z = {dm['z']:+.2f}, p = {dm['p']:.4f}")
ha, hb = ea["markov"] < 0.5, eb["markov"] < 0.5
print(f"Hors marché : A {ha.mean()*100:.1f} % | B {hb.mean()*100:.1f} % | jours où les deux décisions diffèrent : "
      f"{(ha != hb).mean()*100:.1f} %")
pd.DataFrame(lignes).to_csv(out / f"comparaison_signaux{a.suffixe}.csv", index=False)
print("\nRappel : K=3 reste la règle principale ; cette comparaison est une DÉCLARATION de robustesse, pas un choix.")