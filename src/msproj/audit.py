"""Outils de l'audit J20 : datation du pire drawdown et durée des épisodes hors marché."""
from __future__ import annotations
import numpy as np
import pandas as pd


def datation_drawdown(net: pd.Series) -> dict:
    """Date le pire drawdown d'une série de rendements simples nets.
    La richesse démarre à 1 : un drawdown depuis le point de départ est possible (date_pic = None)."""
    w = (1.0 + net).cumprod()
    pic = np.maximum(w.cummax(), 1.0)
    dd = w / pic - 1.0
    creux = dd.idxmin()
    valeur_pic = float(pic.loc[creux])
    avant = w.loc[:creux]
    dates_pic = avant.index[np.isclose(avant.values, valeur_pic)]
    date_pic = dates_pic[-1] if len(dates_pic) else None        # None : le pic est la richesse initiale
    apres = w.loc[creux:]
    rec = apres.index[apres.values >= valeur_pic - 1e-12]
    date_rec = rec[0] if len(rec) else None                     # None : jamais récupéré
    pos = net.index.get_loc
    return {"max_drawdown": float(dd.min()), "date_pic": date_pic, "date_creux": creux,
            "date_recuperation": date_rec,
            "jours_pic_creux": int(pos(creux) - (pos(date_pic) if date_pic is not None else -1)),
            "jours_creux_recup": None if date_rec is None else int(pos(date_rec) - pos(creux))}


def episodes(masque: pd.Series) -> dict:
    """Statistiques des séquences consécutives de True (ex. jours hors marché)."""
    m = masque.astype(bool)
    groupe = (m != m.shift(fill_value=not m.iloc[0])).cumsum()
    t = m.groupby(groupe).agg(["first", "size"])
    d = t.loc[t["first"].astype(bool), "size"]
    if d.empty:
        return {"n": 0, "moyenne": 0.0, "mediane": 0.0, "max": 0, "courts_5j": 0}
    return {"n": int(len(d)), "moyenne": float(d.mean()), "mediane": float(d.median()),
            "max": int(d.max()), "courts_5j": int((d <= 5).sum())}