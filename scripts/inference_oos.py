"""Tests statistiques (J30-J33) : python scripts\\inference_oos.py [--probas fichier] [--set clé=valeur ...]

Compare les rendements NETS : Markov vs règle naïve, Markov vs buy and hold.
  - bootstrap par blocs circulaires apparié : différence de Sharpe (test PRINCIPAL, fixé a priori),
    de volatilité et de rendement géométrique (secondaires) ;
  - test de Diebold-Mariano à variance HAC sur le différentiel de rendement net quotidien.
Aucune estimation de modèle ici. Écrit inference_oos.csv (écrasé à chaque lancement) dans output_dir."""
import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pandas as pd
from msproj.config import load_config
from msproj.data import load_prices, clean_prices
from msproj.returns import compute_returns, periods_per_year, risk_free_series
from msproj.evaluation import evaluer, CLES, noms_strategies
from msproj.inference import bootstrap_difference, dm_hac, statistiques

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="config.yaml")
ap.add_argument("--set", action="append", default=[], metavar="clé=valeur")
ap.add_argument("--probas", default="probas_oos_filtrees.csv")
a = ap.parse_args()
cfg = load_config(a.config, a.set)
inf = cfg["inference"]
out = Path(cfg["project"]["output_dir"])
ppy = periods_per_year(cfg)
noms = noms_strategies(cfg)
f = out / a.probas
if not f.exists():
    sys.exit(f"Fichier manquant : {f}")
regimes = pd.read_csv(f, index_col=0, parse_dates=True)

px, _ = clean_prices(load_prices(cfg), cfg)
actif = cfg["data"]["trading_asset"] if cfg["data"]["trading_asset"] in px.columns else px.columns[0]
ret = compute_returns(px[actif], cfg["data"]["return_type"]).rename(actif)
r_simple = np.expm1(ret) if cfg["data"]["return_type"] == "log" else ret
res = evaluer(ret, regimes, cfg)
net, expo, table = res["net"], res["exposure"], res["table"]
idx = net.index
rf = risk_free_series(cfg, r_simple.index).reindex(idx).values
print(f"Période : {idx[0].date()} -> {idx[-1].date()} ({len(idx)} jours) | blocs de {inf['block_length']} j, "
      f"{inf['n_boot']} rééchantillons, IC {inf['ci_level']:.0%}")

# contrôle : les statistiques recalculées ici doivent être celles du tableau d'évaluation
for k in CLES:
    s = statistiques(net[k].values, rf, ppy)
    l = table.loc[noms[k]]
    ok = (abs(s["sharpe"] - float(l["sharpe"])) < 0.01 and abs(s["rend_geo"] - float(l["ann_return_geo"])) < 1e-4
          and abs(s["vol"] - float(l["ann_vol"])) < 1e-4)
    print("[OK]    " if ok else "[ÉCHEC] ", f"{noms[k]} : statistiques identiques au tableau d'évaluation")

COMPARAISONS = [("markov", "naive"), ("markov", "buy_hold")]
UNITES = {"sharpe": 1.0, "vol": 100.0, "rend_geo": 100.0}           # vol et rendement affichés en % (Sharpe tel quel)
lignes = []
for ka, kb in COMPARAISONS:
    bs = bootstrap_difference(net[ka].values, net[kb].values, rf, ppy, inf["block_length"], inf["n_boot"],
                              cfg["project"]["seed"], inf["ci_level"], inf.get("chunk", 250))
    dm = dm_hac((net[ka] - net[kb]).values, inf.get("hac_lags"))
    print(f"\n--- {noms[ka]}  MOINS  {noms[kb]} ---")
    for k, u in UNITES.items():
        r = bs[k]
        etiquette = "PRINCIPAL " if k == "sharpe" else "secondaire"
        print(f"{etiquette} {k:9s}: A = {r['obs_a']*u:7.2f}  B = {r['obs_b']*u:7.2f}  écart = {r['obs']*u:+7.2f}  "
              f"IC [{r['ic_bas']*u:+.2f} ; {r['ic_haut']*u:+.2f}]  p = {r['p']:.4f}")
        lignes.append({"comparaison": f"{ka} - {kb}", "test": "bootstrap blocs", "statistique": k,
                       "A": r["obs_a"], "B": r["obs_b"], "ecart": r["obs"], "ic_bas": r["ic_bas"], "ic_haut": r["ic_haut"], "p": r["p"]})
    print(f"Diebold-Mariano HAC ({dm['lags']} retards), rendement net quotidien : écart moyen annualisé = "
          f"{dm['moyenne']*ppy*100:+.2f} %, z = {dm['z']:+.2f}, p = {dm['p']:.4f}")
    lignes.append({"comparaison": f"{ka} - {kb}", "test": "Diebold-Mariano HAC", "statistique": "rendement_net_moyen",
                   "A": np.nan, "B": np.nan, "ecart": dm["moyenne"] * ppy, "ic_bas": np.nan, "ic_haut": np.nan, "p": dm["p"]})
pd.DataFrame(lignes).to_csv(out / "inference_oos.csv", index=False)

# description (sans test) : le marché les jours où la stratégie est investie / hors marché, par sous-période figée
print("\n--- Rendement annualisé du MARCHÉ selon la position de la stratégie (descriptif, pas un test) ---")
periodes = [("Échantillon complet", idx[0], idx[-1])] + [(f"{d0[:4]}-{d1[:4]}", pd.Timestamp(d0), pd.Timestamp(d1))
                                                         for d0, d1 in inf["sous_periodes"]]
rm = r_simple.reindex(idx)
rows = []
for nom, d0, d1 in periodes:
    m = (idx >= d0) & (idx <= d1)
    for k in ("markov", "naive"):
        hors = expo[k][m] < 0.5
        rows.append({"période": nom, "stratégie": k, "jours": int(m.sum()), "hors marché %": round(hors.mean() * 100, 1),
                     "marché jours investis % an": round(rm[m][~hors].mean() * ppy * 100, 1),
                     "marché jours hors marché % an": round(rm[m][hors].mean() * ppy * 100, 1)})
print(pd.DataFrame(rows).to_string(index=False))
print("\nRappel : le test principal (différence de Sharpe net) est fixé a priori ; les autres lignes sont secondaires.")