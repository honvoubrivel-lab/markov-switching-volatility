"""Estimation du modèle de base (J9-J11) : python scripts\\estimer_modele_base.py [--set clé=valeur ...]
Estime avec plusieurs graines (stabilité), garde la meilleure, sauvegarde summary(), tableau des régimes
et probabilités. Résultats dans project.output_dir."""
import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import pandas as pd
from msproj.config import load_config
from msproj.data import load_prices, clean_prices
from msproj.returns import compute_returns
from msproj.regimes import multi_start, regime_table

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="config.yaml")
ap.add_argument("--set", action="append", default=[], metavar="clé=valeur")
a = ap.parse_args()
cfg = load_config(a.config, a.set)
out = Path(cfg["project"]["output_dir"]); out.mkdir(parents=True, exist_ok=True)

px, _ = clean_prices(load_prices(cfg), cfg)
actif = cfg["data"]["trading_asset"] if cfg["data"]["trading_asset"] in px.columns else px.columns[0]
y = compute_returns(px[actif], cfg["data"]["return_type"]).rename(actif)
e = cfg["estimation"]
if e["start"]: y = y.loc[pd.Timestamp(e["start"]):]
if e["end"]:   y = y.loc[:pd.Timestamp(e["end"])]
print(f"Estimation sur {actif} : {len(y)} observations, {y.index[0].date()} -> {y.index[-1].date()}")

tab, best = multi_start(y, cfg)
print("\nStabilité selon la graine (même loglik = même optimum) :\n", tab.round(4).to_string())
reg = regime_table(best, cfg)
print("\nRégimes (meilleure estimation) :\n", reg.round(4).to_string())
print("\nMatrice de transition P[i,j] = P(S_t=i | S_t-1=j) :\n", pd.DataFrame(best.transition).round(4).to_string())
tab.to_csv(out / "stabilite_graines.csv"); reg.to_csv(out / "regimes.csv")
(out / "summary_modele_base.txt").write_text(str(best.result.summary()), encoding="utf-8")
best.filtered.to_csv(out / "probas_filtrees_insample.csv"); best.smoothed.to_csv(out / "probas_lissees_insample.csv")
print(f"\nFichiers écrits dans {out}")