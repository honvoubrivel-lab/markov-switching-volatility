"""Comparaison des spécifications (J13) : python scripts\\comparer_modeles.py [--set clé=valeur ...]
K=2 contre K=3, avec ou sans AR(1), par AIC/BIC. Les spécifications se règlent dans config.yaml (comparison.specs).
Attention : peut prendre plusieurs minutes sur 9 000 observations."""
import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import pandas as pd
from msproj.config import load_config
from msproj.data import load_prices, clean_prices
from msproj.returns import compute_returns
from msproj.regimes import compare_specs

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
print(f"Comparaison sur {actif} : {len(y)} observations, {y.index[0].date()} -> {y.index[-1].date()}")
tab = compare_specs(y, cfg)
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 20)
print("\n", tab.round(1).to_string())
tab.to_csv(out / "comparaison_specifications.csv")
print(f"\nÉcrit : {out / 'comparaison_specifications.csv'}")