"""Figure clé n°1 (J12) : python scripts\\figure_regimes.py [--set clé=valeur ...]
Lit les résultats de scripts\\estimer_modele_base.py (prix propres, probabilités lissées et filtrées)
dans project.output_dir et trace le graphique des régimes."""
import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import pandas as pd
from msproj.config import load_config
from msproj.plots import plot_regimes

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="config.yaml")
ap.add_argument("--set", action="append", default=[], metavar="clé=valeur")
a = ap.parse_args()
cfg = load_config(a.config, a.set)
out = Path(cfg["project"]["output_dir"])
actif = cfg["data"]["trading_asset"]
for f in ("prix_propres.csv", "probas_lissees_insample.csv", "probas_filtrees_insample.csv", "regimes.csv"):
    if not (out / f).exists():
        sys.exit(f"Fichier manquant : {out / f}. Lancer d'abord scripts\\controle_donnees.py et scripts\\estimer_modele_base.py")
prix = pd.read_csv(out / "prix_propres.csv", index_col=0, parse_dates=True)[actif]
lisse = pd.read_csv(out / "probas_lissees_insample.csv", index_col=0, parse_dates=True)
filtre = pd.read_csv(out / "probas_filtrees_insample.csv", index_col=0, parse_dates=True)["stress"]
tab = pd.read_csv(out / "regimes.csv", index_col=0)      # étiquettes, volatilités et poids de chaque régime
print("Figure écrite :", plot_regimes(prix, lisse, filtre, tab, cfg, out / "figure1_regimes.png"))