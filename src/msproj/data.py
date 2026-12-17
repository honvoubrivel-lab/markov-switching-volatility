"""Chargement des données : yfinance, CSV ou synthétique. Tout est piloté par la config."""
from __future__ import annotations
import logging
from pathlib import Path
import numpy as np
import pandas as pd

log = logging.getLogger(__name__)


def _synthetic(cfg: dict) -> pd.DataFrame:
    """Prix simulés par une chaîne de Markov à plusieurs états. La vraie séquence de régimes
    est connue, ce qui permet de vérifier plus tard que le modèle les retrouve."""
    sy, seed = cfg["data"]["synthetic"], cfg["project"]["seed"]
    rng = np.random.default_rng(seed)
    n = sy["n_obs"]
    mu, sig, stay = map(np.asarray, (sy["mu"], sy["sigma"], sy["p_stay"]))
    k = len(mu)
    states = np.zeros(n, dtype=int)
    for t in range(1, n):
        if rng.random() < stay[states[t - 1]]:
            states[t] = states[t - 1]                      # on reste dans le régime
        else:
            others = [j for j in range(k) if j != states[t - 1]]
            states[t] = rng.choice(others)                  # on change de régime
    ret = rng.normal(mu[states], sig[states])               # rendement ~ N(mu_régime, sigma_régime)
    idx = pd.bdate_range(pd.Timestamp(cfg["data"]["start"]), periods=n)
    asset = cfg["data"]["trading_asset"]
    prices = pd.DataFrame({asset: 100 * np.exp(np.cumsum(ret))}, index=idx)
    prices.index.name = "Date"
    prices.attrs["true_states"] = pd.Series(states, index=idx)
    return prices


def _from_yfinance(cfg: dict) -> pd.DataFrame:
    import yfinance as yf
    d = cfg["data"]
    cache = Path(d["cache_dir"])
    cache.mkdir(parents=True, exist_ok=True)
    key = f"{'_'.join(t.replace('^', '') for t in d['tickers'])}_{d['start']}_{d['end']}.csv"
    f = cache / key
    if d["use_cache"] and f.exists():                       # évite de retélécharger
        return pd.read_csv(f, index_col=0, parse_dates=True)
    raw = yf.download(d["tickers"], start=d["start"], end=d["end"], auto_adjust=False,
                      progress=False)
    if raw is None or raw.empty:
        raise RuntimeError("yfinance n'a renvoyé aucune donnée")
    px = raw[d["price_field"]]
    if isinstance(px, pd.Series):
        px = px.to_frame(d["tickers"][0])
    px = px.dropna(how="all")
    px.index.name = "Date"
    if d["use_cache"]:
        px.to_csv(f)
    return px


def _from_csv(cfg: dict) -> pd.DataFrame:
    return pd.read_csv(cfg["data"]["csv_path"], index_col=0, parse_dates=True).sort_index()


def load_prices(cfg: dict) -> pd.DataFrame:
    """Renvoie un tableau de prix (une colonne par ticker), coupé aux dates de la config
    et rééchantillonné à la fréquence demandée."""
    d = cfg["data"]
    src = d["source"]
    try:
        if src == "yfinance":
            px = _from_yfinance(cfg)
        elif src == "csv":
            px = _from_csv(cfg)
        else:
            px = _synthetic(cfg)
    except Exception as exc:
        if d["fallback_to_synthetic"]:
            log.warning("ÉCHEC %s (%s) -> DONNÉES SYNTHÉTIQUES (résultats non économiques)", src, exc)
            px = _synthetic(cfg)
        else:
            raise
    if d["start"]:
        px = px.loc[pd.Timestamp(d["start"]):]
    if d["end"]:
        px = px.loc[:pd.Timestamp(d["end"])]
    if d["frequency"] != "D":
        rule = {"W": "W-FRI", "M": "ME"}[d["frequency"]]
        px = px.resample(rule).last().dropna(how="all")
    return px



def clean_prices(px: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, dict]:
    """Nettoyage et alignement des calendriers (J6).
    - on ne garde que les dates où l'actif de trading est coté (calendrier de référence) ;
    - pour les autres séries (VIX...), un trou est comblé par la dernière valeur connue, au plus
      `data.max_ffill` jours d'affilée (report vers l'avant : n'utilise que le passé, pas de look-ahead) ;
    - les lignes qui restent incomplètes sont supprimées.
    Renvoie les prix propres et un rapport chiffré de ce qui a été fait."""
    d = cfg["data"]
    ref = d["trading_asset"] if d["trading_asset"] in px.columns else px.columns[0]
    report = {"n_lignes_initiales": int(len(px)),
              "manquants_initiaux": {c: int(px[c].isna().sum()) for c in px.columns}}
    out = px.loc[px[ref].notna()].copy()                       # calendrier de l'actif de trading
    report["lignes_sans_actif_de_trading"] = int(len(px) - len(out))
    autres = [c for c in out.columns if c != ref]
    if autres:
        out[autres] = out[autres].ffill(limit=d["max_ffill"])  # report limité de la dernière valeur connue
    avant = len(out)
    out = out.dropna()
    report["lignes_supprimees_incompletes"] = int(avant - len(out))
    report["n_lignes_finales"] = int(len(out))
    return out, report