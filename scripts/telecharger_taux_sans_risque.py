"""Télécharge le taux des bons du Trésor US 3 mois (^IRX, en % annuel) : python scripts\\telecharger_taux_sans_risque.py
Écrit data\\rf_tbill3m.csv. Ensuite, dans config.yaml : risk_free.source: csv et risk_free.csv_path: data/rf_tbill3m.csv"""
import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import pandas as pd
from msproj.config import load_config

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="config.yaml")
ap.add_argument("--set", action="append", default=[], metavar="clé=valeur")
ap.add_argument("--ticker", default="^IRX")
ap.add_argument("--sortie", default="data/rf_tbill3m.csv")
a = ap.parse_args()
cfg = load_config(a.config, a.set)
import yfinance as yf
df = yf.download(a.ticker, start=cfg["data"]["start"], end=cfg["data"].get("end"), auto_adjust=False, progress=False)
s = df["Close"]
s = (s.iloc[:, 0] if hasattr(s, "columns") else s).dropna()
s.index = pd.to_datetime(s.index).tz_localize(None)
s.name = "tbill_3m_pct_annuel"
Path(a.sortie).parent.mkdir(parents=True, exist_ok=True)
s.to_frame().to_csv(a.sortie)
print(f"{len(s)} valeurs, {s.index[0].date()} -> {s.index[-1].date()} ; min {s.min():.2f} %, max {s.max():.2f} %, dernière {s.iloc[-1]:.2f} %")
print("Écrit :", a.sortie)