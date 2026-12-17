"""Boucle hors échantillon (Phase 4) : python scripts\\lancer_boucle_oos.py [options] [--set clé=valeur ...]

  --essai N   : ne calcule que N ré-estimations, mesure le temps et projette la durée totale (à faire d'abord !)
  --reprendre : repart du fichier de sauvegarde si le calcul a été interrompu
Écrit dans project.output_dir : probas_oos_filtrees.csv (colonnes rang_0 = calme ... dernière = stress)."""
import argparse
import logging
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import pandas as pd
from msproj.config import load_config
from msproj.data import load_prices, clean_prices
from msproj.returns import compute_returns
from msproj.rolling import rolling_filtered_regimes

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="config.yaml")
ap.add_argument("--set", action="append", default=[], metavar="clé=valeur")
ap.add_argument("--essai", type=int, default=None, metavar="N", help="nombre de ré-estimations pour un essai chronométré")
ap.add_argument("--reprendre", action="store_true", help="reprend le calcul interrompu")
ap.add_argument("--sortie", default="probas_oos_filtrees.csv", help="nom du fichier de résultats")
a = ap.parse_args()
logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")   # affiche les non-convergences
cfg = load_config(a.config, a.set)
if a.essai:
    cfg["rolling"]["max_steps"] = a.essai
out = Path(cfg["project"]["output_dir"]); out.mkdir(parents=True, exist_ok=True)

px, _ = clean_prices(load_prices(cfg), cfg)
actif = cfg["data"]["trading_asset"] if cfg["data"]["trading_asset"] in px.columns else px.columns[0]
y = compute_returns(px[actif], cfg["data"]["return_type"]).rename(actif)
r = cfg["rolling"]
total_refits = len(range(r["window_length"] - 1, len(y), r["reestimation_every"]))
prevu = min(total_refits, r["max_steps"]) if r["max_steps"] else total_refits
print(f"Actif {actif} : {len(y)} rendements ({y.index[0].date()} -> {y.index[-1].date()})")
print(f"K = {cfg['model']['k_regimes']}, fenêtre {r['window_length']} j ({r['window_type']}), ré-estimation tous les {r['reestimation_every']} j")
print(f"Ré-estimations : {prevu} à faire sur {total_refits} au total")

def avancement(faits, total, sec):
    if faits % 10 == 0 or faits == total:
        reste = sec / faits * (total - faits)
        print(f"  {faits}/{total}  écoulé {sec/60:.1f} min  reste ~{reste/60:.1f} min", flush=True)

t0 = time.time()
fichier = out / (a.sortie if not a.essai else "probas_oos_essai.csv")
journal = out / ("journal_essai.csv" if a.essai else
                 "journal_boucle_oos.csv" if a.sortie == "probas_oos_filtrees.csv" else f"journal_{Path(a.sortie).stem}.csv")
reg = rolling_filtered_regimes(y, cfg, checkpoint=fichier, reprendre=a.reprendre and not a.essai,
                               checkpoint_every=20, progress=avancement, journal_path=journal)
duree = time.time() - t0
manquants = [y.index[t] for t in range(r["window_length"] - 1, len(y), r["reestimation_every"])[:prevu] if y.index[t] not in reg.index]
print(f"\nTerminé en {duree/60:.1f} min. Signaux : {len(reg)} dates, du {reg.index[0].date()} au {reg.index[-1].date()}")
if a.essai:
    par = duree / a.essai
    print(f"Temps par ré-estimation : {par:.1f} s -> boucle complète ({total_refits}) ≈ {par*total_refits/3600:.1f} h")
if manquants and not a.essai:
    print(f"\n!!! {len(manquants)} bloc(s) non calculé(s) (ex. {manquants[0].date()}). "
          f"Relance : python scripts\\lancer_boucle_oos.py --reprendre   (seuls ces blocs seront refaits)")
elif not a.essai:
    print("\nVérification : aucun bloc manquant, la série de signaux est complète.")
if journal.exists():
    j = pd.read_csv(journal, index_col=0)
    print(f"\nJournal d'audit ({journal.name}) : {len(j)} ré-estimations\n"
          f"  convergées du 1er coup            : {int((j['attempts'] == 1).sum())}\n"
          f"  rattrapées par une graine de secours : {int(((j['attempts'] > 1) & j['converged']).sum())}\n"
          f"  NON convergées (signal gardé)      : {int((~j['converged']).sum())}")
print("Moyenne des probabilités :\n", reg.mean().round(3).to_string())
print(f"Fichier : {fichier}")