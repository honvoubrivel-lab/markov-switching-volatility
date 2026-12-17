"""Audit de l'extension cible de volatilité : python scripts\\audit_cible_vol.py [--probas f] [--parametres f] [--set clé=valeur ...]

Recalcule par des boucles explicites (sans réutiliser les fonctions testées) les prévisions, les poids, les coûts, les métriques,
le QLIKE et le test de Diebold-Mariano, et vérifie l'absence de look-ahead. Sort avec le code 1 si un contrôle échoue."""
import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import pandas as pd
from msproj.audit_cible import controles
from msproj.cible_vol import charger_entrees, executer
from msproj.config import load_config

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="config.yaml")
ap.add_argument("--set", action="append", default=[], metavar="clé=valeur")
ap.add_argument("--probas", default="probas_oos_filtrees.csv", help="probabilités filtrées OOS (dans output_dir)")
ap.add_argument("--parametres", default=None, help="paramètres des ré-estimations (défaut : parametres_oos_K<K>.csv)")
ap.add_argument("--perf-base", default="performance_strategies.csv", help="tableau de l'évaluation de base, pour le lien avec la règle binaire (a)")
a = ap.parse_args()
cfg = load_config(a.config, a.set)
out_dir = Path(cfg["project"]["output_dir"])
param_f = a.parametres or f"parametres_oos_K{cfg['model']['k_regimes']}.csv"
ret, regimes, params, partiel = charger_entrees(cfg, a.probas, param_f)
if partiel:
    sys.exit("Version partielle des signaux : l'audit n'a de sens que sur la boucle complète.")
res = executer(ret, regimes, params, cfg, bootstrap=False, sensibilites=False)
pb = out_dir / a.perf_base
perf_base = pd.read_csv(pb, index_col=0) if pb.exists() else None
if perf_base is None:
    print(f"(pas de {pb.name} : le lien avec l'évaluation de base n'est pas contrôlé ; lancer scripts\\evaluer_strategies.py)\n")
lignes = controles(ret, regimes, params, cfg, res, perf_base)
for nom, ok, detail in lignes:
    print(f"[{'OK   ' if ok else 'ÉCHEC'}] {nom}" + (f"  ({detail})" if detail else ""))
n_ok = sum(ok for _, ok, _ in lignes)
print(f"\n{n_ok}/{len(lignes)} contrôles réussis.")
sys.exit(0 if n_ok == len(lignes) else 1)