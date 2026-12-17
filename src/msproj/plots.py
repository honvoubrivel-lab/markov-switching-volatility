"""Graphiques de contrôle (J5, J6), lisibles d'un coup d'œil. Tout est piloté par la config
(événements, fenêtres, échelle) : rien n'est écrit en dur."""
from __future__ import annotations
from pathlib import Path
import matplotlib
matplotlib.use("Agg")           # pas de fenêtre : on enregistre dans un fichier
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import textwrap

# Palette (une couleur par rôle, texte toujours en encre sombre, grille discrète)
BLEU, ORANGE = "#2a78d6", "#eb6834"
ENCRE, ENCRE_2, GRILLE, FOND = "#0b0b0b", "#52514e", "#e6e5e1", "#fcfcfb"


def _style(ax) -> None:
    """Fond clair, grille horizontale discrète, pas de cadre inutile."""
    ax.set_facecolor(FOND)
    ax.grid(axis="y", color=GRILLE, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRILLE)
    ax.tick_params(colors=ENCRE_2, labelsize=9, length=0)


def _titres(fig, titre: str, sous_titre: str) -> None:
    fig.text(0.01, 0.985, titre, ha="left", va="top", fontsize=14, fontweight="bold", color=ENCRE)
    fig.text(0.01, 0.995 - 0.055, sous_titre, ha="left", va="top", fontsize=10, color=ENCRE_2)


def _evenements(ax, idx: pd.DatetimeIndex, cfg: dict, labels: bool = True) -> None:
    """Traits verticaux discrets (+ libellé vertical si labels=True) pour les événements de la config
    qui tombent dans la période. Les libellés ne sont écrits que sur un panneau pour ne pas se superposer aux courbes."""
    for ev in cfg["diagnostics"].get("events") or []:
        d = pd.Timestamp(ev["date"])
        if idx[0] <= d <= idx[-1]:
            ax.axvline(d, color=ENCRE_2, lw=0.8, ls=(0, (2, 3)), alpha=0.8, zorder=1)
            if labels:
                ax.text(d, 0.98, ev["label"] + " ", transform=ax.get_xaxis_transform(), rotation=90,
                        ha="right", va="top", fontsize=8, color=ENCRE_2,
                        bbox=dict(facecolor=FOND, edgecolor="none", alpha=0.85, pad=1.5))


def _sauver(fig, path: str | Path, dpi: int) -> Path:
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, facecolor=FOND)
    plt.close(fig)
    return path


def plot_prices(px: pd.DataFrame, cfg: dict, path: str | Path) -> Path:
    """Panneau du haut : prix de l'actif de trading. Panneau du bas : VIX (indice de la peur) si disponible.
    Deux panneaux plutôt que deux axes : chaque série garde sa propre échelle, sans confusion possible."""
    d, dg = cfg["data"], cfg["diagnostics"]
    ref = d["trading_asset"] if d["trading_asset"] in px.columns else px.columns[0]
    autres = [c for c in px.columns if c != ref]
    vix = autres[0] if autres else None
    n = 2 if vix else 1
    fig, axes = plt.subplots(n, 1, figsize=(11, 6.2 if vix else 4.6), sharex=True, facecolor=FOND,
                             gridspec_kw={"height_ratios": [3, 1.3] if vix else [1]})
    axes = np.atleast_1d(axes)
    fig.subplots_adjust(top=0.84 if vix else 0.80, left=0.07, right=0.97, bottom=0.07, hspace=0.12)

    a = axes[0]; _style(a)
    a.plot(px.index, px[ref], color=BLEU, lw=1.6)
    if dg["log_price_axis"]:
        a.set_yscale("log")
        a.yaxis.set_major_locator(matplotlib.ticker.LogLocator(base=10, subs=(1, 2, 5)))   # 100, 200, 500, 1000...
        a.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}".replace(",", " ")))
        a.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    a.set_ylabel(f"{ref}" + (" (échelle log)" if dg["log_price_axis"] else ""), color=ENCRE_2, fontsize=9)
    _evenements(a, px.index, cfg)
    a.annotate(f"{px[ref].iloc[-1]:,.0f}".replace(",", " "), (px.index[-1], px[ref].iloc[-1]), xytext=(6, 0),
               textcoords="offset points", color=BLEU, fontsize=10, fontweight="bold", va="center")

    if vix:
        b = axes[1]; _style(b)
        b.fill_between(px.index, px[vix], color=ORANGE, alpha=0.25, lw=0)
        b.plot(px.index, px[vix], color=ORANGE, lw=1.0)
        b.set_ylabel(vix, color=ENCRE_2, fontsize=9)
        _evenements(b, px.index, cfg, labels=False)
        i = px[vix].idxmax()
        b.annotate(f"Maximum : {px[vix].max():.0f}\n({i.date()})", (i, px[vix].max()), xytext=(12, -4),
                   textcoords="offset points", fontsize=9, color=ENCRE, va="top",
                   arrowprops=dict(arrowstyle="-", color=ENCRE_2, lw=0.8))
    marge = (px.index[-1] - px.index[0]) * 0.05          # place pour l'étiquette de fin de courbe
    axes[0].set_xlim(px.index[0], px.index[-1] + marge)
    _titres(fig, f"{ref} : prix sur {(px.index[-1] - px.index[0]).days / 365.25:.0f} ans",
            ("Les pointillés marquent les crises ; " + (f"le {vix} (indice de peur du marché) monte à chaque fois."
                                                         if vix else "à chaque crise, le prix chute.")))
    return _sauver(fig, path, dg["plot_dpi"])


def plot_returns(ret: pd.Series, cfg: dict, path: str | Path) -> Path:
    """Haut : rendements quotidiens avec les jours extrêmes annotés. Bas : volatilité glissante annualisée.
    On y voit que la volatilité vient par grappes : le fondement d'un modèle à régimes."""
    from .returns import periods_per_year
    dg = cfg["diagnostics"]
    ppy, w = periods_per_year(cfg), dg["rolling_vol_window"]
    pct = ret * 100
    vol = ret.rolling(w).std() * np.sqrt(ppy) * 100
    vol_lt = ret.std() * np.sqrt(ppy) * 100

    fig, (a, b) = plt.subplots(2, 1, figsize=(11, 6.2), sharex=True, facecolor=FOND,
                               gridspec_kw={"height_ratios": [1.6, 1]})
    fig.subplots_adjust(top=0.84, left=0.07, right=0.97, bottom=0.07, hspace=0.12)
    _style(a); _style(b)

    a.plot(pct.index, pct.values, color=BLEU, lw=0.5)
    sd = pct.std()
    for k in (2, -2):
        a.axhline(k * sd, color=ENCRE_2, lw=0.8, ls=(0, (4, 3)))
    box = dict(facecolor=FOND, edgecolor="none", alpha=0.85, pad=1.5)
    a.text(pct.index[-1], 2 * sd, f"+2 écarts-types ({2 * sd:.1f} %) ", fontsize=8, color=ENCRE_2, va="bottom", ha="right", bbox=box)
    a.text(pct.index[-1], -2 * sd, f"−2 écarts-types ({-2 * sd:.1f} %) ", fontsize=8, color=ENCRE_2, va="top", ha="right", bbox=box)
    a.axhline(0, color=ENCRE_2, lw=0.6)
    a.set_ylabel("Rendement quotidien (%)", color=ENCRE_2, fontsize=9)
    lim = pct.abs().max() * 1.2
    a.set_ylim(-lim, lim)                                  # marge pour que les annotations ne sortent pas du cadre
    a.set_xlim(pct.index[0], pct.index[-1])
    # jours extrêmes : les plus gros écarts en valeur absolue, espacés d'au moins 400 jours pour éviter les doublons
    choisis = []
    for dte in pct.abs().sort_values(ascending=False).index:
        if all(abs((dte - c).days) > 400 for c in choisis):
            choisis.append(dte)
        if len(choisis) >= dg["n_extremes_labelled"]:
            break
    for j, dte in enumerate(choisis):
        v = pct[dte]
        a.annotate(f"{dte.date()}\n{v:+.1f} %", (dte, v), xytext=(14 if j % 2 == 0 else -14, 0), textcoords="offset points",
                   ha="left" if j % 2 == 0 else "right", va="center", fontsize=8.5, color=ENCRE,
                   arrowprops=dict(arrowstyle="-", color=ENCRE_2, lw=0.8))

    b.fill_between(vol.index, vol, color=ORANGE, alpha=0.25, lw=0)
    b.plot(vol.index, vol, color=ORANGE, lw=1.1)
    b.axhline(vol_lt, color=ENCRE_2, lw=0.9, ls=(0, (4, 3)))
    b.text(vol.index[-1], vol_lt, f"Moyenne sur toute la période : {vol_lt:.0f} % ", fontsize=8.5, color=ENCRE_2,
           va="bottom", ha="right", bbox=box)
    b.set_ylabel(f"Volatilité sur {w} jours\n(annualisée, %)", color=ENCRE_2, fontsize=9)
    _evenements(a, ret.index, cfg, labels=True)
    _evenements(b, ret.index, cfg, labels=False)
    _titres(fig, "Rendements quotidiens et volatilité",
            "Les rendements restent calmes, puis explosent : la volatilité vient par vagues. C'est ce que le modèle à régimes doit capter.")
    return _sauver(fig, path, dg["plot_dpi"])




def _couleurs_regimes(k: int) -> list[str]:
    """Une couleur par régime, du plus calme au plus volatil : bleu pâle pour le calme, puis une rampe
    orange clair -> orange foncé (plus le régime est volatil, plus la couleur est intense)."""
    if k == 2:
        return ["#cfe0f5", "#eb6834"]
    rampe = np.linspace(0, 1, k - 1)
    a, b = np.array([0xf7, 0xc9, 0xa9]), np.array([0xc2, 0x41, 0x0c])
    return ["#cfe0f5"] + ["#%02x%02x%02x" % tuple((a + (b - a) * t).astype(int)) for t in rampe]


def plot_regimes(prix: pd.Series, lisse: pd.DataFrame, filtre_stress: pd.Series, tab: pd.DataFrame,
                 cfg: dict, path: str | Path) -> Path:
    """Figure clé n°1 (J12), pour K régimes quelconque.
    Haut : prix (échelle log), fond coloré selon le régime le plus probable (le calme reste blanc).
    Milieu : probabilités lissées de tous les régimes, empilées (leur somme fait toujours 1).
    Bas : probabilité du régime le plus volatil, lissée (utilise tout l'échantillon) contre filtrée (temps réel).
    `lisse` : colonnes regime_0..regime_{K-1} ; `tab` : sortie de regime_table (étiquettes, volatilités, poids)."""
    dg, seuil = cfg["diagnostics"], cfg["strategy"]["threshold"]
    idx = lisse.index
    prix = prix.reindex(idx)
    ordre = list(tab.sort_values("volatilite_annualisee").index)             # du plus calme au plus volatil
    couleurs = dict(zip(ordre, _couleurs_regimes(len(ordre))))
    nom = {r: f"{tab.loc[r, 'regime']} ({tab.loc[r, 'volatilite_annualisee'] * 100:.0f} % de vol., "
              f"{tab.loc[r, 'poids_long_terme'] * 100:.0f} % du temps)" for r in ordre}
    probas = lisse[ordre]
    plus_probable = probas.idxmax(axis=1)
    top = ordre[-1]

    fig, (a, m, b) = plt.subplots(3, 1, figsize=(11, 8.4), sharex=True, facecolor=FOND,
                                  gridspec_kw={"height_ratios": [2.2, 1.1, 1.1]})
    fig.subplots_adjust(top=0.88, left=0.07, right=0.97, bottom=0.06, hspace=0.16)
    for ax in (a, m, b):
        _style(ax)

    a.plot(idx, prix, color=BLEU, lw=1.4)
    for r in ordre[1:]:                                                          # le régime calme reste sans ombrage
        a.fill_between(idx, 0, 1, where=(plus_probable == r).values, transform=a.get_xaxis_transform(),
                       color=couleurs[r], alpha=0.45, lw=0)
    if dg["log_price_axis"]:
        a.set_yscale("log")
        a.yaxis.set_major_locator(matplotlib.ticker.LogLocator(base=10, subs=(1, 2, 5)))
        a.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}".replace(",", " ")))
        a.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    a.set_ylabel(prix.name or "Prix", color=ENCRE_2, fontsize=9)
    _evenements(a, idx, cfg)

    m.stackplot(idx, [probas[r].values for r in ordre], colors=[couleurs[r] for r in ordre], lw=0,
                labels=[nom[r] for r in ordre])
    m.set_ylim(0, 1); m.set_ylabel("Probabilités lissées\n(empilées)", color=ENCRE_2, fontsize=9)
    m.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), fontsize=8.5, frameon=False, ncol=len(ordre),
             labelcolor=ENCRE_2, handlelength=1.2, columnspacing=1.2)

    b.fill_between(idx, probas[top], color=couleurs[top], alpha=0.55, lw=0)
    b.plot(idx, probas[top], color=couleurs[top], lw=1.0, label="Lissée (utilise tout l'échantillon)")
    b.plot(idx, filtre_stress.reindex(idx), color=ENCRE, lw=0.7, alpha=0.85, label="Filtrée (temps réel)")
    b.axhline(seuil, color=ENCRE_2, lw=0.9, ls=(0, (4, 3)))
    b.text(idx[-1], seuil, f"seuil {seuil:.1f} ", fontsize=8.5, color=ENCRE_2, va="bottom", ha="right",
           bbox=dict(facecolor=FOND, edgecolor="none", alpha=0.9, pad=1.5))
    b.set_ylim(0, 1.02); b.set_xlim(idx[0], idx[-1])
    b.set_ylabel(f"P({tab.loc[top, 'regime']})", color=ENCRE_2, fontsize=9)
    b.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), fontsize=8.5, frameon=False, ncol=2, labelcolor=ENCRE_2)
    _titres(fig, f"Régimes de volatilité détectés par le modèle de Markov (K = {len(ordre)})",
            "Plus la couleur est foncée, plus la volatilité du régime est élevée. Estimation sur toute la période : ce n'est pas encore un test hors échantillon.")
    return _sauver(fig, path, dg["plot_dpi"])

def plot_performance(net: pd.DataFrame, expo: pd.DataFrame, table: pd.DataFrame, cfg: dict, path: str | Path,
                     partiel: bool = False) -> Path:
    """Figure clé n°2 : richesse cumulée (échelle log) et pertes depuis le plus haut, pour les 3 stratégies.
    Les étiquettes sont écrites au bout des courbes (pas de légende à décoder). `net` : rendements simples nets de coûts."""
    from .evaluation import CLES, noms_strategies
    from .metrics import drawdown_series, wealth_index
    noms = noms_strategies(cfg)
    couleur = {"markov": ORANGE, "naive": BLEU, "buy_hold": ENCRE_2}
    epaisseur = {"markov": 1.8, "naive": 1.3, "buy_hold": 1.3}
    cout = cfg["strategy"]["transaction_cost_bp"]
    idx = net.index
    fig, (a, b) = plt.subplots(2, 1, figsize=(11, 7.6), sharex=True, facecolor=FOND,
                               gridspec_kw={"height_ratios": [2.3, 1]})
    fig.subplots_adjust(top=0.84, left=0.07, right=0.78, bottom=0.07, hspace=0.12)
    for ax in (a, b):
        _style(ax)
    for k in CLES:
        w = wealth_index(net[k])
        a.plot(idx, w, color=couleur[k], lw=epaisseur[k])
        a.text(idx[-1], w.iloc[-1], "  " + textwrap.fill(noms[k], 24).replace("\n", "\n  ") + f"\n  ×{w.iloc[-1]:.1f}",
               color=couleur[k], fontsize=8.5, va="center", ha="left", fontweight="bold" if k == "markov" else "normal")
        dd = drawdown_series(net[k])
        b.plot(idx, dd * 100, color=couleur[k], lw=1.0 if k != "markov" else 1.4, alpha=0.95)
    a.set_yscale("log")
    a.yaxis.set_major_locator(matplotlib.ticker.LogLocator(base=10, subs=(1, 2, 5)))
    a.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"×{v:g}"))
    a.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    a.set_ylabel("Valeur de 1 investi\n(échelle log)", color=ENCRE_2, fontsize=9)
    b.set_ylabel("Perte depuis le plus haut (%)", color=ENCRE_2, fontsize=9)
    b.set_xlim(idx[0], idx[-1])
    _evenements(a, idx, cfg, labels=False)
    _evenements(b, idx, cfg, labels=False)
    sous = (f"Hors échantillon, net de coûts ({cout} bp par changement de position).\n"
            f"Décision en t appliquée en t+{cfg['strategy']['delay']} ; probabilités filtrées uniquement (jamais lissées).")
    if partiel:
        sous = "VERSION PARTIELLE (boucle non terminée) : ne pas interpréter.\n" + sous
    _titres(fig, "Que vaut la stratégie à régimes face à la règle naïve et au buy-and-hold ?", sous)
    return _sauver(fig, path, cfg["diagnostics"]["plot_dpi"])