"""Audit J20 : python scripts\\audit_J20.py [--probas fichier] [--set clé=valeur ...]

Aucune estimation, aucune figure : on relit les probabilités OOS et on contrôle la chaîne d'évaluation.
Écrit (écrasés à chaque lancement) : audit_J20_par_annee.csv, audit_J20_drawdowns.csv dans output_dir.
Le seuil (0,5) reste figé : cet audit ne sert pas à le choisir."""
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
from msproj.strategy import risk_off_probability, exposure_from_stress
from msproj.benchmark import naive_vol_signal
from msproj.audit import datation_drawdown, episodes

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="config.yaml")
ap.add_argument("--set", action="append", default=[], metavar="clé=valeur")
ap.add_argument("--probas", default="probas_oos_filtrees.csv", help="même défaut que evaluer_strategies.py")
a = ap.parse_args()
cfg = load_config(a.config, a.set)
s = cfg["strategy"]
out = Path(cfg["project"]["output_dir"])
ppy = periods_per_year(cfg)
noms = noms_strategies(cfg)
bilan = []


def titre(t):
    print("\n" + "=" * 8, t, "=" * 8)


def verifier(nom, ok, detail=""):
    bilan.append(bool(ok))
    print("[OK]    " if ok else "[ÉCHEC] ", nom, detail)


# ---------- 1. fichier de probabilités ----------
titre("1. Fichier de probabilités")
f = out / a.probas
if not f.exists():
    sys.exit(f"Fichier manquant : {f}")
regimes = pd.read_csv(f, index_col=0, parse_dates=True)
print(f"Fichier lu : {f} | {len(regimes)} dates, {regimes.index[0].date()} -> {regimes.index[-1].date()}")
verifier("dates croissantes, sans doublon", regimes.index.is_monotonic_increasing and not regimes.index.has_duplicates)
verifier("aucune valeur manquante", not regimes.isna().any().any())
verifier("probabilités dans [0,1], somme = 1 (tol. 1e-6)",
         regimes.min().min() >= -1e-9 and regimes.max().max() <= 1 + 1e-9 and np.allclose(regimes.sum(axis=1), 1.0, atol=1e-6))
autre = out / "probas_oos.csv"
if autre.exists() and autre.resolve() != f.resolve():
    b = pd.read_csv(autre, index_col=0, parse_dates=True)
    memes = b.shape == regimes.shape and b.index.equals(regimes.index) and np.allclose(b.values, regimes.values, atol=1e-10)
    verifier(f"{f.name} identique à {autre.name}", memes)

# ---------- construction (même chaîne que evaluer_strategies.py) ----------
px, _ = clean_prices(load_prices(cfg), cfg)
actif = cfg["data"]["trading_asset"] if cfg["data"]["trading_asset"] in px.columns else px.columns[0]
ret = compute_returns(px[actif], cfg["data"]["return_type"]).rename(actif)
r_simple = np.expm1(ret) if cfg["data"]["return_type"] == "log" else ret
res = evaluer(ret, regimes, cfg)
net, expo_app, table = res["net"], res["exposure"], res["table"]
idx = net.index
rf = risk_free_series(cfg, r_simple.index)
rf_ev = rf.reindex(idx)
p_stress = risk_off_probability(regimes, s)

# ---------- 2. anti look-ahead côté stratégie ----------
titre("2. Anti look-ahead (côté stratégie)")
verifier("délai d'exécution >= 1 jour", s["delay"] >= 1, f"(delay = {s['delay']})")
absentes = regimes.index.difference(ret.index)
verifier("toutes les dates de probabilités sont des jours de bourse du jeu de prix", len(absentes) == 0, f"({len(absentes)} absentes)")
fenetre = ret.index[(ret.index >= regimes.index[0]) & (ret.index <= regimes.index[-1])]
manq = fenetre.difference(regimes.index)
verifier("aucun jour de bourse sans probabilité dans la fenêtre du fichier", len(manq) == 0, f"({len(manq)} manquants)")
signaux = {"markov": exposure_from_stress(p_stress, s),
           "naive": exposure_from_stress(naive_vol_signal(ret, cfg), s, binary=True)}
for k, e in signaux.items():
    attendu = e.reindex(r_simple.index).shift(s["delay"]).reindex(idx)
    verifier(f"{k} : exposition appliquée en t = signal de t-{s['delay']}", np.allclose(attendu.values, expo_app[k].values))
pos0 = r_simple.index.get_loc(idx[0])
print(f"Première exposition appliquée le {idx[0].date()} avec le signal du {r_simple.index[pos0 - s['delay']].date()}")
T = ret.index[int(len(ret) * 0.7)]
tronque = naive_vol_signal(ret.loc[:T], cfg).fillna(-1).values
complet = naive_vol_signal(ret, cfg).loc[:T].fillna(-1).values
verifier(f"règle naïve : signal inchangé si on supprime le futur (coupure {T.date()})", np.allclose(tronque, complet))
for k in ("markov", "naive"):
    c0 = expo_app[k].corr(r_simple.reindex(idx))
    c1 = expo_app[k].corr(r_simple.shift(-1).reindex(idx))
    print(f"   {k} : corr(exposition t, rendement t) = {c0:+.3f} (une forte valeur positive serait suspecte) ; "
          f"corr(exposition t, rendement t+1) = {c1:+.3f}")

# ---------- 3. taux sans risque ----------
titre("3. Taux sans risque")
print(f"source = {cfg['risk_free']['source']} | taux annuel moyen sur la période : {rf_ev.mean() * ppy * 100:.2f} % "
      f"(min {rf_ev.min() * ppy * 100:.2f} %, max {rf_ev.max() * ppy * 100:.2f} %)")
if cfg["risk_free"]["source"] == "csv":
    brut_rf = pd.read_csv(cfg["risk_free"]["csv_path"], index_col=0, parse_dates=True).iloc[:, 0]
    presents = idx.intersection(brut_rf.index)
    print(f"Jours d'évaluation sans cotation dans le CSV (comblés par ffill) : {len(idx) - len(presents)}")
    ecart = (rf_ev.loc[presents] - brut_rf.loc[presents] / 100 / ppy).abs().max()
    verifier("rf utilisé = CSV / 100 / 252 sur les jours cotés", ecart < 1e-12, f"(écart max {ecart:.2e})")

# ---------- 4. recalcul indépendant ----------
titre("4. Recalcul indépendant des métriques")
for k in CLES:
    exc = net[k] - rf_ev
    sh = exc.mean() / exc.std(ddof=1) * np.sqrt(ppy)
    geo = (1 + net[k]).prod() ** (ppy / len(net)) - 1
    dd = datation_drawdown(net[k])["max_drawdown"]
    l = table.loc[noms[k]]
    ok = abs(sh - float(l["sharpe"])) < 0.01 and abs(geo - float(l["ann_return_geo"])) < 1e-4 and abs(dd - float(l["max_drawdown"])) < 1e-4
    verifier(f"{noms[k]} : Sharpe, rendement géo, max DD = tableau", ok,
             f"(Sharpe {sh:.3f}/{float(l['sharpe']):.3f} ; géo {geo*100:.2f}/{float(l['ann_return_geo'])*100:.2f} % ; DD {dd*100:.2f}/{float(l['max_drawdown'])*100:.2f} %)")

# ---------- 5. point (i) : hors-marché ----------
titre("5. Point (i) : part du temps hors marché")
print("Poids moyen de chaque régime (probas filtrées) :", regimes.mean().round(3).to_dict())
print(f"P(stress) : moyenne {p_stress.mean():.3f} | part des jours > {s['threshold']} : {(p_stress > s['threshold']).mean():.3f} "
      f"| part des jours > 0.9 : {(p_stress > 0.9).mean():.3f}")
print("Quantiles de P(stress) (10, 25, 50, 75, 90 %) :", p_stress.quantile([.1, .25, .5, .75, .9]).round(3).tolist())
par_an = pd.DataFrame({
    "vol_marche": r_simple.reindex(idx).groupby(idx.year).std() * np.sqrt(ppy),
    "rend_marche": (1 + r_simple.reindex(idx)).groupby(idx.year).prod() - 1,
    "p_stress_moy": p_stress.reindex(idx).groupby(idx.year).mean(),
    "markov_hors_marche": (expo_app["markov"] < 0.5).groupby(idx.year).mean(),
    "naif_hors_marche": (expo_app["naive"] < 0.5).groupby(idx.year).mean()})
aff = par_an.copy()
for c in aff.columns:
    aff[c] = (par_an[c] * 100).round(1)
print("\n(en %, par année)\n", aff.to_string())
par_an.to_csv(out / "audit_J20_par_annee.csv")
for k in ("markov", "naive"):
    e = episodes(expo_app[k] < 0.5)
    print(f"{noms[k]} : {e['n']} épisodes hors marché, durée moyenne {e['moyenne']:.1f} j, "
          f"médiane {e['mediane']:.0f} j, max {e['max']} j, {e['courts_5j']} épisodes de 5 jours ou moins")

# ---------- 6. point (ii) : drawdown ----------
titre("6. Point (ii) : datation du pire drawdown")
lignes = []
for k in CLES:
    d = datation_drawdown(net[k])
    d1, d2 = d["date_pic"], d["date_creux"]
    seg = idx[idx <= d2] if d1 is None else idx[(idx > d1) & (idx <= d2)]      # jours de la descente
    lignes.append({"strategie": noms[k], "max_drawdown": d["max_drawdown"], "pic": d1, "creux": d2,
                   "recuperation": d["date_recuperation"], "jours_pic_creux": d["jours_pic_creux"],
                   "jours_creux_recup": d["jours_creux_recup"],
                   "rend_marche_pendant_chute": (1 + r_simple.loc[seg]).prod() - 1,
                   "expo_moy_pendant_chute": expo_app[k].loc[seg].mean(),
                   "hors_marche_pendant_chute": (expo_app[k].loc[seg] < 0.5).mean(),
                   "expo_moy_20_premiers_jours": expo_app[k].loc[seg[:20]].mean()})
dd_tab = pd.DataFrame(lignes).set_index("strategie")
dd_tab.to_csv(out / "audit_J20_drawdowns.csv")
print(dd_tab.T.to_string())

titre("Bilan")
print(f"{sum(bilan)} contrôles réussis sur {len(bilan)}.")
print(f"Point (iii) : le seuil reste figé à {s['threshold']} ; 0,3 / 0,7 seulement en robustesse (J34).")