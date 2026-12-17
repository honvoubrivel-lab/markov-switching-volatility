"""Robustesse J34, partie A (sans ré-estimer le modèle) : python scripts\\robustesse_J34a.py [--probas fichier] [--set clé=valeur ...]

Applique les variantes de config.yaml (robustesse.variantes) aux MÊMES probabilités OOS, puis calcule la performance par
sous-période et sans les blocs rattrapés par une graine de secours (journal). La règle de base n'est jamais modifiée :
chaque ligne est une DÉCLARATION de robustesse, pas un réglage. Les variantes ne doivent pas toucher à la section data.
Écrit robustesse_J34a.csv et robustesse_J34a_blocs.csv (écrasés)."""
import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pandas as pd
from msproj.config import load_config
from msproj.data import load_prices, clean_prices
from msproj.returns import compute_returns, periods_per_year, risk_free_series
from msproj.evaluation import evaluer, CLES
from msproj.metrics import performance_summary

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="config.yaml")
ap.add_argument("--set", action="append", default=[], metavar="clé=valeur")
ap.add_argument("--probas", default="probas_oos_filtrees.csv")
a = ap.parse_args()
base = load_config(a.config, a.set)
out = Path(base["project"]["output_dir"])
ppy = periods_per_year(base)
f = out / a.probas
if not f.exists():
    sys.exit(f"Fichier manquant : {f}")
regimes = pd.read_csv(f, index_col=0, parse_dates=True)
px, _ = clean_prices(load_prices(base), base)
actif = base["data"]["trading_asset"] if base["data"]["trading_asset"] in px.columns else px.columns[0]
ret = compute_returns(px[actif], base["data"]["return_type"]).rename(actif)
r_simple = np.expm1(ret) if base["data"]["return_type"] == "log" else ret
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)

# ---------- 1. variantes ----------
rows = []
for v in base["robustesse"]["variantes"]:
    cfg_v = load_config(a.config, a.set + list(v["set"]))
    t = evaluer(ret, regimes, cfg_v)["table"]                     # lignes dans l'ordre de CLES
    d = {"variante": v["nom"]}
    for i, k in enumerate(CLES):
        d[f"sharpe_{k}"] = float(t.iloc[i]["sharpe"])
    d.update({"geo_markov": float(t.iloc[0]["ann_return_geo"]), "vol_markov": float(t.iloc[0]["ann_vol"]),
              "mdd_markov": float(t.iloc[0]["max_drawdown"]), "hors_marche_markov": float(t.iloc[0]["hors_marche_pct"]),
              "hors_marche_naive": float(t.iloc[1]["hors_marche_pct"]), "chg_an_markov": float(t.iloc[0]["changements_par_an"])})
    rows.append(d)
tab = pd.DataFrame(rows).set_index("variante")
tab.to_csv(out / "robustesse_J34a.csv")

ref = out / "performance_strategies.csv"
if ref.exists():
    sh_ref = pd.read_csv(ref, index_col=0)["sharpe"].values
    ok = np.allclose(sh_ref, [tab.iloc[0][f"sharpe_{k}"] for k in CLES], atol=1e-9)
    print("[OK]    " if ok else "[ÉCHEC] ", "variante de base identique à performance_strategies.csv")
aff = tab.copy()
for c in ("geo_markov", "vol_markov", "mdd_markov", "hors_marche_markov", "hors_marche_naive"):
    aff[c] = (tab[c] * 100).round(1)
for c in [f"sharpe_{k}" for k in CLES]:
    aff[c] = tab[c].round(2)
aff["chg_an_markov"] = tab["chg_an_markov"].round(1)
print("\n--- Variantes (rendement, vol, drawdown, hors-marché en %) ---\n", aff.to_string())

# ---------- 2. sous-périodes et blocs rattrapés (règle de base) ----------
res = evaluer(ret, regimes, base)
net, idx = res["net"], res["net"].index
rf = risk_free_series(base, r_simple.index).reindex(idx)
lignes = []


def resume(masque, etiquette):
    for k in CLES:
        p = performance_summary(net[k][masque], rf[masque], ppy)
        lignes.append({"bloc": etiquette, "stratégie": k, "jours": int(masque.sum()), "sharpe": p["sharpe"],
                       "ann_return_geo": p["ann_return_geo"], "ann_vol": p["ann_vol"], "max_drawdown": p["max_drawdown"]})


resume(np.ones(len(idx), dtype=bool), "Échantillon complet")
for d0, d1 in base["inference"]["sous_periodes"]:
    resume(np.asarray((idx >= pd.Timestamp(d0)) & (idx <= pd.Timestamp(d1))), f"{d0[:4]}-{d1[:4]}")

jf = out / "journal_boucle_oos.csv"
if jf.exists():
    j = pd.read_csv(jf, index_col=0, parse_dates=True).sort_index()
    sauves = j.index[(j["attempts"] > 1) & j["converged"]]
    debuts = list(j.index)
    blocs = pd.DatetimeIndex([])
    for d in sauves:                                              # bloc = dates de signal de d jusqu'à la ré-estimation suivante
        p = debuts.index(d)
        fin = debuts[p + 1] if p + 1 < len(debuts) else regimes.index[-1] + pd.Timedelta(days=1)
        blocs = blocs.union(regimes.index[(regimes.index >= d) & (regimes.index < fin)])
    # un jour d'évaluation t utilise le signal de t - delay : on exclut les jours dont le signal vient d'un bloc rattrapé
    dates_signal = r_simple.index[r_simple.index.get_indexer(idx) - base["strategy"]["delay"]]
    masque = np.asarray(~dates_signal.isin(blocs))
    print(f"\n{len(sauves)} blocs rattrapés par graine de secours ({len(blocs)} jours de signal) ; "
          f"jours d'évaluation exclus : {int((~masque).sum())} sur {len(idx)}")
    resume(masque, "Sans les blocs rattrapés")
else:
    print("\nJournal introuvable : exclusion des blocs rattrapés non faite.")
blocs_tab = pd.DataFrame(lignes)
blocs_tab.to_csv(out / "robustesse_J34a_blocs.csv", index=False)
aff2 = blocs_tab.copy()
for c in ("ann_return_geo", "ann_vol", "max_drawdown"):
    aff2[c] = (blocs_tab[c] * 100).round(1)
aff2["sharpe"] = blocs_tab["sharpe"].round(2)
print("\n--- Sous-périodes et exclusion des blocs rattrapés (règle de base) ---\n", aff2.to_string(index=False))
print("\nRappel : la règle de base (a, seuil 0,5, délai 1) reste la référence ; aucune variante n'est un réglage.")