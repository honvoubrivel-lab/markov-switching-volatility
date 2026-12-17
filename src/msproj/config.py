"""Chargement de la configuration, avec surcharges en ligne de commande."""
from __future__ import annotations
import copy
from pathlib import Path
from typing import Any
import yaml


def _parse_value(raw: str) -> Any:
    """Interprète une valeur écrite en ligne de commande avec les règles YAML
    (nombres, null, listes, dates...)."""
    return yaml.safe_load(raw)


def set_by_path(cfg: dict, dotted: str, value: Any) -> None:
    """Modifie cfg['a']['b'] à partir de la chaîne 'a.b'. Refuse les clés inconnues
    pour qu'une faute de frappe ne soit pas ignorée en silence."""
    keys = dotted.split(".")
    node = cfg
    for k in keys[:-1]:
        if k not in node or not isinstance(node[k], dict):
            raise KeyError(f"Clé de configuration inconnue : '{dotted}' (échec sur '{k}')")
        node = node[k]
    if keys[-1] not in node:
        raise KeyError(f"Clé de configuration inconnue : '{dotted}'")
    node[keys[-1]] = value


def load_config(path: str | Path = "config.yaml", overrides: list[str] | None = None) -> dict:
    """Lit config.yaml, applique les surcharges 'clé.sous_clé=valeur', puis valide."""
    path = Path(path)
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg = copy.deepcopy(cfg)
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"Surcharge invalide '{item}' (format attendu : clé.sous_clé=valeur)")
        k, v = item.split("=", 1)
        set_by_path(cfg, k.strip(), _parse_value(v.strip()))
    # YAML convertit 1990-01-01 en objet date : on normalise en texte
    for sect, key in [("data", "start"), ("data", "end"),
                      ("evaluation", "oos_start"), ("evaluation", "oos_end")]:
        if cfg[sect].get(key) is not None:
            cfg[sect][key] = str(cfg[sect][key])
    cfg["_config_path"] = str(path.resolve())
    validate(cfg)
    return cfg


def validate(cfg: dict) -> None:
    """Refuse les combinaisons incohérentes ou dangereuses."""
    d, m, r, s = cfg["data"], cfg["model"], cfg["rolling"], cfg["strategy"]
    if d["source"] not in {"yfinance", "csv", "synthetic"}:
        raise ValueError("data.source doit être yfinance | csv | synthetic")
    if d["frequency"] not in {"D", "W", "M"}:
        raise ValueError("data.frequency doit être D | W | M")
    if d["trading_asset"] not in d["tickers"] and d["source"] != "synthetic":
        raise ValueError("data.trading_asset doit figurer dans data.tickers")
    if not (m["switching_variance"] or m["switching_mean"]):
        raise ValueError("Au moins un de model.switching_variance / model.switching_mean doit être true")
    if m["k_regimes"] < 2:
        raise ValueError("model.k_regimes >= 2")
    if r["window_length"] < r["min_obs"]:
        raise ValueError("rolling.window_length doit être >= rolling.min_obs")
    if not 0 < s["threshold"] < 1:
        raise ValueError("strategy.threshold doit être dans (0,1)")
    if s["delay"] < 1:
        raise ValueError("strategy.delay >= 1 (sinon biais de look-ahead)")