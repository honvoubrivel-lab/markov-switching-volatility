"""Évaluation hors échantillon (J22-J26) : python scripts\\evaluer_strategies.py [--figures png html] [--forcer] [--set clé=valeur ...]

Lit les probabilités filtrées produites par scripts\\lancer_boucle_oos.py, construit les 3 stratégies
(Markov-switching, règle naïve, buy-and-hold) et écrit TOUJOURS les 2 CSV (écrasés, jamais dupliqués) :
  performance_strategies.csv  (tableau des métriques), rendements_strategies.csv
Les figures ne sont faites QUE si on les demande (--figures png html, ou evaluation.figures dans config.yaml) :
  figure2_performance.png (image fixe)  |  figure2_performance.html (interactive : zoom, rebasage)
Une figure déjà à jour (mêmes signaux, mêmes paramètres) n'est pas refaite, sauf avec --forcer.
Chaque figure a un nom FIXE : elle remplace l'ancienne, il n'y a jamais de nouveau fichier à chaque lancement."""
import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import pandas as pd
from msproj.config import load_config
from msproj.data import load_prices, clean_prices
from msproj.returns import compute_returns
from msproj.evaluation import evaluer
from msproj.plots import plot_performance
from msproj.cache_figures import empreinte, a_jour, memoriser

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="config.yaml")
ap.add_argument("--set", action="append", default=[], metavar="clé=valeur")
ap.add_argument("--probas", default="probas_oos_filtrees.csv", help="fichier de probabilités OOS (dans output_dir)")
ap.add_argument("--figures", nargs="+", choices=["png", "html"], default=None,
                help="figures à produire (défaut : celles de evaluation.figures dans config.yaml, sinon aucune)")
ap.add_argument("--forcer", action="store_true", help="refait les figures même si elles sont à jour")
ap.add_argument("--suffixe", default="", help="suffixe des fichiers de sortie (ex. _essai) pour ne rien écraser")
a = ap.parse_args()
cfg = load_config(a.config, a.set)
out = Path(cfg["project"]["output_dir"])
f = out / a.probas
if not f.exists():
    sys.exit(f"Fichier manquant : {f}. Lancer d'abord scripts\\lancer_boucle_oos.py")
regimes = pd.read_csv(f, index_col=0, parse_dates=True)
if regimes.shape[1] != cfg["model"]["k_regimes"]:
    sys.exit(f"Le fichier a {regimes.shape[1]} régimes mais model.k_regimes = {cfg['model']['k_regimes']}")

px, _ = clean_prices(load_prices(cfg), cfg)
actif = cfg["data"]["trading_asset"] if cfg["data"]["trading_asset"] in px.columns else px.columns[0]
ret = compute_returns(px[actif], cfg["data"]["return_type"]).rename(actif)

partiel = regimes.index[-1] < ret.index[-1] - pd.Timedelta(days=7)      # la boucle n'est pas arrivée à la fin des données
if partiel:
    print(f"!!! VERSION PARTIELLE : signaux jusqu'au {regimes.index[-1].date()} seulement (données jusqu'au {ret.index[-1].date()}).\n"
          "!!! Sert à vérifier que la chaîne fonctionne. NE PAS interpréter les performances.\n")
res = evaluer(ret, regimes, cfg)
d0, d1 = res["periode"]
print(f"Période d'évaluation commune : {d0.date()} -> {d1.date()}  ({len(res['net'])} jours), "
      f"règle de sortie : {cfg['strategy']['exit_rule']}, seuil {cfg['strategy']['threshold']}, coût {cfg['strategy']['transaction_cost_bp']} bp")
t = res["table"].copy()
aff = t.copy()
for c in ("ann_return_geo", "ann_vol", "max_drawdown", "hors_marche_pct", "cout_annuel"):
    aff[c] = (t[c] * 100).round(2).astype(str) + " %"
for c in ("sharpe", "sharpe_brut", "changements_par_an"):
    aff[c] = t[c].round(2)
aff["n_obs"] = t["n_obs"].astype(int)
print("\n", aff.to_string())
t.to_csv(out / f"performance_strategies{a.suffixe}.csv")
pd.concat({"net": res["net"], "exposition": res["exposure"]}, axis=1).to_csv(out / f"rendements_strategies{a.suffixe}.csv")

demandees = a.figures if a.figures is not None else (cfg["evaluation"].get("figures") or [])
if not demandees:
    print("\nAucune figure demandée (ajouter --figures png html pour en produire).")
# empreinte = signaux + paramètres qui influencent la figure : si rien n'a changé, on ne la refait pas
param_fig = {"strategy": cfg["strategy"], "benchmark_naive": cfg["benchmark_naive"],
             "evaluation": {k: v for k, v in cfg["evaluation"].items() if k != "figures"},
             "k": cfg["model"]["k_regimes"], "events": cfg["diagnostics"].get("events"),
             "dpi": cfg["diagnostics"]["plot_dpi"], "partiel": bool(partiel)}
sig = empreinte(pd.concat([res["net"], res["exposure"].add_prefix("expo_")], axis=1), param_fig)
for fmt in demandees:
    cible = out / f"figure2_performance{a.suffixe}.{fmt}"
    if a_jour(cible, sig) and not a.forcer:
        print(f"Figure {cible.name} déjà à jour : non refaite (--forcer pour la refaire).")
        continue
    if fmt == "png":
        plot_performance(res["net"], res["exposure"], t, cfg, cible, partiel=partiel)
    else:
        from msproj.plots_interactifs import plot_performance_interactif
        plot_performance_interactif(res["net"], res["exposure"], cfg, cible, partiel=partiel)
    memoriser(cible, sig)
    print("Figure écrite :", cible)