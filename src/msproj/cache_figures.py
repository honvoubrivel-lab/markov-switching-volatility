"""Évite de régénérer une figure identique à chaque lancement : on mémorise une « empreinte » des données et des
paramètres qui l'ont produite (fichier .sig à côté de la figure). Si l'empreinte n'a pas changé et que la figure existe,
on ne la refait pas. Changer un paramètre (seuil, règle, coût...) ou les signaux change l'empreinte -> la figure est refaite."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import pandas as pd


def empreinte(donnees: pd.DataFrame, parametres: dict) -> str:
    """Empreinte (sha1) d'un tableau de données + d'un dictionnaire de paramètres."""
    h = hashlib.sha1()
    h.update(pd.util.hash_pandas_object(donnees, index=True).values.tobytes())
    h.update(json.dumps(parametres, sort_keys=True, default=str).encode("utf-8"))
    return h.hexdigest()


def _sig(path: Path) -> Path:
    return path.with_name(path.name + ".sig")


def a_jour(path: str | Path, signature: str) -> bool:
    """Vrai si la figure existe ET a été produite avec exactement cette empreinte."""
    path = Path(path)
    return path.exists() and _sig(path).exists() and _sig(path).read_text().strip() == signature


def memoriser(path: str | Path, signature: str) -> None:
    _sig(Path(path)).write_text(signature)