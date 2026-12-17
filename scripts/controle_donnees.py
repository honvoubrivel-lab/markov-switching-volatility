"""Contrôle des données (J5-J7) : python scripts\\controle_donnees.py [--set clé=valeur ...]
Télécharge/charge les prix, nettoie, calcule les rendements, trace les graphiques, calcule les
statistiques descriptives et le test ADF. Résultats dans le dossier project.output_dir."""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from msproj.config import load_config
from msproj.data import load_prices, clean_prices
from msproj.returns import compute_returns
from msproj.diagnostics import descriptive_stats, adf_test
from msproj.plots import plot_prices, plot_returns

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="config.yaml")
ap.add_argument("--set", action="append", default=[], metavar="clé=valeur")
a = ap.parse_args()
cfg = load_config(a.config, a.set)
out = Path(cfg["project"]["output_dir"])
out.mkdir(parents=True, exist_ok=True)

px_brut = load_prices(cfg)
px, rapport = clean_prices(px_brut, cfg)
px.to_csv(out / "prix_propres.csv")
print("Rapport de nettoyage :", json.dumps(rapport, ensure_ascii=False))

actif = cfg["data"]["trading_asset"] if cfg["data"]["trading_asset"] in px.columns else px.columns[0]
ret = compute_returns(px[actif], cfg["data"]["return_type"]).rename(actif)
ret.to_csv(out / "rendements.csv")
print("Graphiques :", plot_prices(px, cfg, out / "graphique_prix.png"), plot_returns(ret, cfg, out / "graphique_rendements.png"))

stats = descriptive_stats(ret, cfg)
adf = adf_test(ret, cfg)
stats.to_csv(out / "statistiques_descriptives.csv", header=["valeur"])
(out / "adf.json").write_text(json.dumps(adf, indent=2, ensure_ascii=False), encoding="utf-8")
print("\nStatistiques descriptives :\n", stats.to_string())
print("\nTest ADF :", json.dumps(adf, indent=2, ensure_ascii=False))