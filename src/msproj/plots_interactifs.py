"""Figure de performance INTERACTIVE (page HTML autonome, s'ouvre dans le navigateur).
Zoom à la souris (cadre, molette, déplacement), boutons 1/5/10/20 ans, info-bulle commune à tous les panneaux,
clic sur la légende pour masquer une courbe, et un bouton « Rebaser sur la fenêtre visible » : quand il est activé,
les courbes repartent de 1 au début de la zone zoomée, ce qui permet de comparer les stratégies à partir d'un même point."""
from __future__ import annotations
from pathlib import Path
import pandas as pd
from .metrics import drawdown_series, wealth_index
from .evaluation import CLES, noms_strategies

BLEU, ORANGE, GRIS, ENCRE, ENCRE_2, GRILLE, FOND = "#2a78d6", "#eb6834", "#52514e", "#0b0b0b", "#52514e", "#e6e5e1", "#fcfcfb"

# Script exécuté dans la page : recalcule les courbes quand la zone visible change (si le bouton est activé).
_JS = """
(function () {
  var gd = document.getElementById('{plot_id}');
  var IDX = [0,1,2,3,4,5,6,7];                       // courbes concernées : richesses, rapports, pertes
  var orig = {}; IDX.forEach(function (i) { orig[i] = Array.from(gd.data[i].y); });
  var x = Array.from(gd.data[0].x), n = x.length, on = false, busy = false;

  function fenetre() {                               // positions [début, fin] de la zone visible
    var r = gd._fullLayout.xaxis.range, lo = String(r[0]).slice(0, 10), hi = String(r[1]).slice(0, 10), i0 = n - 1, i1 = 0, i;
    for (i = 0; i < n; i++) { if (x[i] >= lo) { i0 = i; break; } }
    for (i = n - 1; i >= 0; i--) { if (x[i] <= hi) { i1 = i; break; } }
    return [i0, Math.max(i0, i1)];
  }
  function etendue(vals, ks, i0, i1, positif) {      // min et max des courbes ks sur la fenêtre
    var mn = Infinity, mx = -Infinity;
    ks.forEach(function (k) { for (var i = i0; i <= i1; i++) { var v = vals[k][i];
      if (v === null || !isFinite(v) || (positif && v <= 0)) continue; if (v < mn) mn = v; if (v > mx) mx = v; } });
    return [mn, mx];
  }
  function ajuster(vals) {                           // cale les axes verticaux sur ce qui est visible
    var w = fenetre(), i0 = w[0], i1 = w[1], a = etendue(vals, [0, 1, 2], i0, i1, true),
        b = etendue(vals, [3, 4], i0, i1, false), c = etendue(vals, [5, 6, 7], i0, i1, false), up = {};
    if (isFinite(a[0])) up['yaxis.range'] = [Math.log10(a[0]) - 0.03, Math.log10(a[1]) + 0.03];
    if (isFinite(b[0])) { var lo = Math.min(b[0], 1), hi = Math.max(b[1], 1), p = (hi - lo) * 0.08 + 1e-9; up['yaxis2.range'] = [lo - p, hi + p]; }
    if (isFinite(c[0])) up['yaxis3.range'] = [c[0] - 0.06 * Math.abs(c[0]) - 0.5, 1.5];
    Plotly.relayout(gd, up);
  }
  function calc() {                                  // courbes rebasées à 1 au début de la fenêtre
    var i0 = fenetre()[0], out = {}, k, i;
    for (k = 0; k < 5; k++) { out[k] = orig[k].map(function (v) { return v === null ? null : v / orig[k][i0]; }); }
    for (k = 0; k < 3; k++) {                        // pertes depuis le plus haut DE LA FENÊTRE
      var pic = -Infinity, d = new Array(n);
      for (i = 0; i < n; i++) {
        if (i < i0) { d[i] = null; continue; }
        pic = Math.max(pic, out[k][i]); d[i] = (out[k][i] / pic - 1) * 100;
      }
      out[5 + k] = d;
    }
    return out;
  }
  function appliquer(vals) {                         // remplace les courbes, garde le zoom, recale les axes
    var xr = gd._fullLayout.xaxis.range.slice(); busy = true;
    function restaurer(essai) {                      // Plotly remet parfois le zoom à zéro après un changement de données : on le rétablit jusqu'à ce qu'il tienne
      Plotly.relayout(gd, { 'xaxis.range': xr, 'xaxis2.range': xr, 'xaxis3.range': xr, 'xaxis4.range': xr, 'xaxis5.range': xr }).then(function () {
        var r = gd._fullLayout.xaxis.range;
        if ((String(r[0]).slice(0, 10) !== String(xr[0]).slice(0, 10) || String(r[1]).slice(0, 10) !== String(xr[1]).slice(0, 10)) && essai < 6) {
          setTimeout(function () { restaurer(essai + 1); }, 60);
        } else { ajuster(vals); setTimeout(function () { busy = false; }, 150); }
      });
    }
    Plotly.restyle(gd, { y: IDX.map(function (i) { return vals[i]; }) }, IDX).then(function () { setTimeout(function () { restaurer(0); }, 30); });
  }
  var b = document.createElement('button');
  b.style.cssText = 'margin:8px 0 0 70px;padding:6px 12px;font:13px sans-serif;border:1px solid #bbb;border-radius:6px;background:#fff;cursor:pointer';
  function etiquette() { b.textContent = 'Rebaser sur la fenêtre visible : ' + (on ? 'OUI' : 'NON'); b.style.background = on ? '#ffe8dc' : '#fff'; }
  etiquette();
  b.onclick = function () { on = !on; etiquette(); appliquer(on ? calc() : orig); };
  gd.parentNode.insertBefore(b, gd);
  gd.on('plotly_relayout', function (ev) {
    if (busy) return;
    if (!Object.keys(ev).some(function (k) { return /^xaxis\\d*\\.(range|autorange)/.test(k); })) return;
    if (on) appliquer(calc()); else ajuster(orig);
  });
})();
"""


def plot_performance_interactif(net: pd.DataFrame, expo: pd.DataFrame, cfg: dict, path: str | Path,
                                partiel: bool = False) -> Path:
    """net : rendements simples nets de coûts (colonnes markov, naive, buy_hold) ; expo : expositions appliquées."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    noms = noms_strategies(cfg)
    coul = {"markov": ORANGE, "naive": BLEU, "buy_hold": GRIS}
    larg = {"markov": 2.2, "naive": 1.5, "buy_hold": 1.5}
    x = net.index.strftime("%Y-%m-%d").tolist()
    w = {k: wealth_index(net[k]) for k in CLES}
    dd = {k: drawdown_series(net[k]) * 100 for k in CLES}
    rel = {k: w[k] / w["buy_hold"] for k in ("markov", "naive")}
    L = lambda s: [None if pd.isna(v) else round(float(v), 6) for v in s]        # listes simples : lisibles par le script de la page

    fig = make_subplots(rows=5, cols=1, shared_xaxes=True, vertical_spacing=0.03, row_heights=[0.36, 0.20, 0.20, 0.08, 0.08])
    for k in CLES:                                                                  # courbes 0-2 : richesse
        fig.add_trace(go.Scatter(x=x, y=L(w[k]), name=noms[k], legendgroup=k, line=dict(color=coul[k], width=larg[k]),
                                 hovertemplate="%{y:.2f}×"), row=1, col=1)
    for k in ("markov", "naive"):                                                   # courbes 3-4 : rapport à buy-and-hold
        fig.add_trace(go.Scatter(x=x, y=L(rel[k]), name=f"{noms[k]} ÷ buy-and-hold", legendgroup=k, showlegend=False,
                                 line=dict(color=coul[k], width=larg[k]), hovertemplate="%{y:.2f}"), row=2, col=1)
    for k in CLES:                                                                  # courbes 5-7 : pertes depuis le plus haut
        fig.add_trace(go.Scatter(x=x, y=L(dd[k]), name=noms[k], legendgroup=k, showlegend=False,
                                 line=dict(color=coul[k], width=larg[k] * 0.8), hovertemplate="%{y:.1f} %"), row=3, col=1)
    for r, k in ((4, "markov"), (5, "naive")):                                      # courbes 8-9 : exposition appliquée (1 = investi)
        fig.add_trace(go.Scatter(x=x, y=L(expo[k]), name=noms[k], legendgroup=k, showlegend=False, line_shape="hv",
                                 line=dict(color=coul[k], width=0.8), fill="tozeroy", hovertemplate="%{y:.0f}"), row=r, col=1)
    fig.add_hline(y=1, line=dict(color=ENCRE_2, width=1, dash="dot"), row=2, col=1)

    for ev in cfg["diagnostics"].get("events") or []:                              # événements de la config
        d = pd.Timestamp(ev["date"])
        if net.index[0] <= d <= net.index[-1]:
            fig.add_vline(x=d.strftime("%Y-%m-%d"), line=dict(color=ENCRE_2, width=0.8, dash="dot"), opacity=0.6)
            fig.add_annotation(x=d.strftime("%Y-%m-%d"), y=1, yref="y domain", xref="x", text=ev["label"], textangle=-90,
                               showarrow=False, xanchor="right", yanchor="top", font=dict(size=10, color=ENCRE_2))

    cout, delai = cfg["strategy"]["transaction_cost_bp"], cfg["strategy"]["delay"]
    titre = "Stratégie à régimes, règle naïve et buy-and-hold : performances hors échantillon"
    sous = f"Net de {cout} bp par changement de position, décision en t appliquée en t+{delai}, probabilités filtrées uniquement."
    if partiel:
        sous = "VERSION PARTIELLE (boucle non terminée), ne pas interpréter. " + sous
    fig.update_layout(
        title=dict(text=f"<b>{titre}</b><br><sup>{sous}</sup>", x=0.01, font=dict(color=ENCRE)),
        height=980, paper_bgcolor=FOND, plot_bgcolor=FOND, hovermode="x unified", font=dict(color=ENCRE_2, size=12),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0.0), margin=dict(l=70, r=30, t=110, b=30),
        hoverlabel=dict(bgcolor="white"))
    fig.update_xaxes(showgrid=False, type="date", showspikes=True, spikemode="across", spikethickness=1, spikecolor=GRILLE)
    fig.update_yaxes(gridcolor=GRILLE, zeroline=False)
    fig.update_xaxes(rangeselector=dict(buttons=[
        dict(count=1, label="1 an", step="year", stepmode="backward"), dict(count=5, label="5 ans", step="year", stepmode="backward"),
        dict(count=10, label="10 ans", step="year", stepmode="backward"), dict(count=20, label="20 ans", step="year", stepmode="backward"),
        dict(step="all", label="Tout")], y=1.03, x=0.62), row=1, col=1)
    reperes = [0.5, 0.7, 1, 1.5, 2, 3, 4, 5, 7, 10, 15, 20, 30, 40, 50, 70, 100, 150, 200, 300]
    fig.update_yaxes(title_text="Valeur de 1 investi", type="log", tickmode="array", tickvals=reperes,
                     ticktext=[f"×{v:g}" for v in reperes], minor=dict(showgrid=False), row=1, col=1)
    fig.update_yaxes(title_text="÷ buy-and-hold", row=2, col=1)
    fig.update_yaxes(title_text="Perte (%)", row=3, col=1)
    fig.update_yaxes(title_text="Markov", range=[-0.05, 1.1], tickvals=[0, 1], ticktext=["cash", "investi"], fixedrange=True, row=4, col=1)
    fig.update_yaxes(title_text="Naïve", range=[-0.05, 1.1], tickvals=[0, 1], ticktext=["cash", "investi"], fixedrange=True, row=5, col=1)

    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(path), include_plotlyjs=True, full_html=True, post_script=_JS,
                   config={"scrollZoom": True, "displaylogo": False, "responsive": True})
    return path