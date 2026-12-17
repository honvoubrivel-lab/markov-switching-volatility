"""Tests de msproj.cible_vol : réponses connues calculées à la main, recalcul indépendant par boucle explicite,
propriétés (bande, plafond), et chaîne complète sur un marché SIMULÉ à paramètres connus."""
import math
import numpy as np
import pandas as pd
import pytest
from msproj.cible_vol import (appliquer_bande, bootstrap_apparie, diebold_mariano_hac, executer, indices_blocs_circulaires,
                              poids_calibre_apres_coup, poids_cible, verifier_couverture, vol_par_annee)
from msproj.prevision_vol import ParametresRegimes

PPY = 252


# ---------------------------------------------------------------------------------------------------------------- poids
def test_poids_cible_valeurs_connues():
    sigma_ann = pd.Series([0.20, 0.10, 0.05, 0.40])
    v = (sigma_ann / math.sqrt(PPY)) ** 2                              # variance quotidienne qui donne ces vols annualisées
    np.testing.assert_allclose(poids_cible(v, 0.10, 1.0, PPY).to_numpy(), [0.5, 1.0, 1.0, 0.25], atol=1e-12)
    np.testing.assert_allclose(poids_cible(v, 0.10, 0.4, PPY).to_numpy(), [0.4, 0.4, 0.4, 0.25], atol=1e-12)   # plafond
    assert poids_cible(pd.Series([np.nan, 1e-4]), 0.1, 1.0, PPY).isna().tolist() == [True, False]
    with pytest.raises(ValueError):
        poids_cible(pd.Series([0.0]), 0.1, 1.0, PPY)


def test_volatilite_du_portefeuille_egale_la_cible_si_non_plafonne():
    # vol du portefeuille = w x vol du marché : avec w = cible / vol, on retrouve la cible (rf constant)
    sigma = 0.25
    w = float(poids_cible(pd.Series([(sigma / math.sqrt(PPY)) ** 2]), 0.10, 1.0, PPY).iloc[0])
    assert w * sigma == pytest.approx(0.10, rel=1e-12)


# ---------------------------------------------------------------------------------------------------------------- bande
def test_bande_exemple_main():
    w = pd.Series([0.50, 0.55, 0.62, 0.50, 0.45, 0.38, 0.38])
    # 0,55 : écart 0,05 -> on garde 0,50 ; 0,62 : écart 0,12 -> 0,62 ; 0,50 : écart 0,12 -> 0,50 ; 0,45 : garde ; 0,38 : écart 0,12 -> 0,38
    np.testing.assert_allclose(appliquer_bande(w, 0.10).to_numpy(), [0.50, 0.50, 0.62, 0.50, 0.50, 0.38, 0.38])
    np.testing.assert_allclose(appliquer_bande(w, 0.0).to_numpy(), w.to_numpy())           # bande 0 : on suit w* tel quel


def test_bande_ecart_exactement_egal_a_la_bande_ne_change_pas():
    w = pd.Series([0.50, 0.60])                                        # écart 0,10 pile (aux flottants près) : n'est pas « supérieur »
    assert appliquer_bande(w, 0.10).tolist() == [0.50, 0.50]


def test_bande_dates_sans_poids_au_debut_et_trou_refuse():
    h = appliquer_bande(pd.Series([np.nan, np.nan, 0.5, 0.52]), 0.1)
    assert h.iloc[:2].isna().all() and h.iloc[2] == 0.5 and h.iloc[3] == 0.5
    with pytest.raises(ValueError, match="manquant"):
        appliquer_bande(pd.Series([0.5, np.nan, 0.5]), 0.1)


def test_bande_proprietes_et_boucle_independante():
    rng = np.random.default_rng(5)
    w = pd.Series(np.clip(0.6 + np.cumsum(rng.normal(0, 0.03, 3000)), 0.1, 1.0))
    for bande in (0.0, 0.05, 0.10, 0.20):
        h = appliquer_bande(w, bande)
        assert (np.abs(h - w) <= bande + 1e-12).all()                  # jamais plus loin de w* que la bande
        # recalcul indépendant : on liste les dates de changement à la main
        cour, ref = w.iloc[0], []
        for x in w:
            if abs(x - cour) > bande + 1e-12:
                cour = x
            ref.append(cour)
        np.testing.assert_array_equal(h.to_numpy(), np.array(ref))
        assert (h.diff().abs().dropna() > 0).sum() <= (w.diff().abs().dropna() > 0).sum()     # la bande ne crée pas de changement
        assert h.diff().abs().sum() <= w.diff().abs().sum() + 1e-12                          # ni de rotation : inégalité triangulaire


# ---------------------------------------------------------------------------------------------------------------- Diebold-Mariano
def test_dm_valeurs_connues_calculees_a_la_main():
    d = [1.0, 2.0, 3.0, 4.0, 5.0]
    r0 = diebold_mariano_hac(d, lags=0)                                # g0 = 2 ; z = 3 / racine(2/5)
    assert r0["lrv"] == pytest.approx(2.0) and r0["stat"] == pytest.approx(3 / math.sqrt(0.4))
    assert r0["p"] == pytest.approx(math.erfc(r0["stat"] / math.sqrt(2)))
    r1 = diebold_mariano_hac(d, lags=1)                                # g1 = 0,8 ; lrv = 2 + 2 x 0,5 x 0,8 = 2,8
    assert r1["lrv"] == pytest.approx(2.8) and r1["stat"] == pytest.approx(3 / math.sqrt(2.8 / 5))
    nul = diebold_mariano_hac([1.0, -1.0, 1.0, -1.0, 1.0, -1.0], lags=0)
    assert nul["moyenne"] == 0 and nul["stat"] == 0 and nul["p"] == pytest.approx(1.0)


def test_dm_recalcul_par_double_boucle():
    rng = np.random.default_rng(2)
    d = rng.normal(0.01, 1.0, 400) + 0.5 * np.roll(rng.normal(0, 1, 400), 1)
    T, L = len(d), 10
    m = sum(d) / T
    gam = [sum((d[t] - m) * (d[t - j] - m) for t in range(j, T)) / T for j in range(L + 1)]
    lrv = gam[0] + 2 * sum((1 - j / (L + 1)) * gam[j] for j in range(1, L + 1))
    r = diebold_mariano_hac(d, L)
    assert r["lrv"] == pytest.approx(lrv, rel=1e-12) and r["stat"] == pytest.approx(m / math.sqrt(lrv / T), rel=1e-12)


def test_dm_taille_proche_du_nominal_sous_h0():
    rng = np.random.default_rng(11)
    z = np.array([diebold_mariano_hac(rng.normal(0, 1, 1500), 10)["stat"] for _ in range(300)])
    assert 0.85 < z.std() < 1.15 and abs(z.mean()) < 0.15
    assert 0.02 < np.mean(np.abs(z) > 1.96) < 0.09


def test_dm_refuse_nan_et_serie_trop_courte():
    with pytest.raises(ValueError):
        diebold_mariano_hac([1.0, np.nan, 2.0, 3.0] * 10, 2)
    with pytest.raises(ValueError):
        diebold_mariano_hac([1.0, 2.0], 5)


# ---------------------------------------------------------------------------------------------------------------- bootstrap
def test_indices_blocs_circulaires():
    rng = np.random.default_rng(0)
    idx = indices_blocs_circulaires(103, 20, 50, rng)
    assert idx.shape == (50, 103) and idx.min() >= 0 and idx.max() < 103
    for k in range(50):                                                # à l'intérieur d'un bloc, indices consécutifs (modulo n)
        for b in range(5):
            bloc = idx[k, b * 20:(b + 1) * 20]
            np.testing.assert_array_equal(np.diff(bloc) % 103, 1)


def test_bootstrap_apparie_detecte_une_vraie_difference_et_pas_une_difference_nulle():
    rng = np.random.default_rng(4)
    b = pd.Series(rng.normal(0.0004, 0.01, 2000), index=pd.bdate_range("2000-01-03", periods=2000))
    net = pd.DataFrame({"a": 1.5 * b, "b": b, "c": b.copy()})
    rf = pd.Series(0.0, index=b.index)
    out = bootstrap_apparie(net, rf, [("a", "b"), ("b", "c")], PPY, 20, 400, 0.95, 100, 1).set_index(["a", "statistique"])
    vol = out.loc[("a", "vol")]
    assert vol["difference"] == pytest.approx(0.5 * b.std(ddof=1) * math.sqrt(PPY), rel=1e-9)
    assert vol["ic_bas"] > 0 and vol["p"] < 0.01
    nul = out.loc[("b", "sharpe")]                                     # b et c identiques : différence exactement nulle, p = 1
    assert nul["difference"] == 0 and nul["p"] == 1.0
    assert out.loc[("a", "sharpe")]["difference"] == pytest.approx(0.0, abs=1e-9)   # même Sharpe (1,5 x b a le même Sharpe que b)


def test_bootstrap_stats_egales_a_performance_summary():
    from msproj.metrics import performance_summary
    rng = np.random.default_rng(8)
    idx = pd.bdate_range("2000-01-03", periods=800)
    r = pd.Series(rng.normal(0.0003, 0.01, 800), index=idx)
    rf = pd.Series(0.00005, index=idx)
    out = bootstrap_apparie(pd.DataFrame({"a": r, "z": 0 * r}), rf, [("a", "z")], PPY, 20, 100, 0.95, 50, 3)
    ps = performance_summary(r, rf, PPY)
    ref = {"vol": ps["ann_vol"] - 0.0, "rend_geo": ps["ann_return_geo"] - performance_summary(0 * r, rf, PPY)["ann_return_geo"]}
    o = out.set_index("statistique")["difference"]
    assert o["vol"] == pytest.approx(ref["vol"], rel=1e-10) and o["rend_geo"] == pytest.approx(ref["rend_geo"], rel=1e-10)


# ---------------------------------------------------------------------------------------------------------------- divers
def test_poids_calibre_apres_coup():
    rng = np.random.default_rng(1)
    idx = pd.bdate_range("2000-01-03", periods=2000)
    r = pd.Series(rng.normal(0.0003, 0.012, 2000), index=idx)
    rf = pd.Series(0.0, index=idx)
    c = poids_calibre_apres_coup(r, rf, 0.10, PPY)
    assert c == pytest.approx(0.10 / (r.std(ddof=1) * math.sqrt(PPY)), rel=1e-9)     # rf nul : la vol est linéaire en c
    assert poids_calibre_apres_coup(r * 0.1, rf, 0.10, PPY) == 1.0                  # marché déjà sous la cible : pas de levier


def test_vol_par_annee_ecarte_les_annees_partielles():
    idx = pd.bdate_range("1999-12-20", "2001-12-31")
    r = pd.Series(np.random.default_rng(0).normal(0, 0.01, len(idx)), index=idx)
    assert list(vol_par_annee(r, PPY, 60).index) == [2000, 2001]                    # 1999 n'a que quelques jours


def _params(dates, k=3):
    P = np.eye(k)
    return ParametresRegimes(pd.DatetimeIndex(dates), np.zeros((len(dates), k)), np.tile([1e-4, 2e-4, 3e-4], (len(dates), 1)),
                             np.tile(P, (len(dates), 1, 1)))


def test_verifier_couverture():
    dates = pd.bdate_range("2000-01-03", periods=23)
    verifier_couverture(_params(dates[::5]), dates, 5)                              # ré-estimation toutes les 5 dates : ok
    with pytest.raises(ValueError, match="trop anciens"):
        verifier_couverture(_params(dates[::5][:3]), dates, 5)                       # fichier tronqué : refusé
    with pytest.raises(ValueError, match="pas une date"):
        verifier_couverture(_params([pd.Timestamp("1999-01-04")]), dates, 5)
    with pytest.raises(ValueError, match="précèdent"):
        verifier_couverture(_params(dates[3::5]), dates, 5)


# ---------------------------------------------------------------------------------------------------------------- simulation complète
P_SIM = np.array([[0.97, 0.015, 0.0], [0.03, 0.97, 0.03], [0.0, 0.015, 0.97]])   # P[a, b] = P(S_t = a | S_(t-1) = b), colonnes à 1
MU_SIM = np.array([0.0004, 0.0, -0.0004])
S2_SIM = np.array([0.005, 0.010, 0.025]) ** 2                                   # vols annualisées environ 8 %, 16 %, 40 %
N_AVANT, N_EVAL = 300, 4500


def _marche(seed=21):
    rng = np.random.default_rng(seed)
    n = N_AVANT + N_EVAL
    s = np.zeros(n, dtype=int)
    for t in range(1, n):
        s[t] = rng.choice(3, p=P_SIM[:, s[t - 1]])
    r = rng.normal(MU_SIM[s], np.sqrt(S2_SIM[s]))
    pi, filt = np.ones(3) / 3, np.empty((n, 3))                                  # filtre de Hamilton écrit à part, vrais paramètres
    for t in range(n):
        pred = P_SIM @ pi
        f = np.exp(-0.5 * (r[t] - MU_SIM) ** 2 / S2_SIM) / np.sqrt(2 * np.pi * S2_SIM)
        pi = pred * f / (pred * f).sum()
        filt[t] = pi
    idx = pd.bdate_range("1990-01-02", periods=n)
    regimes = pd.DataFrame(filt[N_AVANT:], index=idx[N_AVANT:], columns=["rang_0", "rang_1", "rang_2"])
    d = regimes.index[::5]
    params = ParametresRegimes(d, np.tile(MU_SIM, (len(d), 1)), np.tile(S2_SIM, (len(d), 1)), np.tile(P_SIM, (len(d), 1, 1)))
    return pd.Series(r, index=idx, name="X"), regimes, params


def _cfg(**ext_over):
    ext = {"cible": 0.10, "plafond": 1.0, "bande": 0.10, "ewma_lambda": 0.94, "ewma_init": 250, "fenetre_vol_courte": 20,
           "hac_lags": 10, "seuil_test": 0.025, "annee_min_obs": 60, "seuil_vol_excessive": 1.2,
           "sensibilites": {"cible": [0.08, 0.12], "bande": [0.0, 0.05, 0.20]}}
    ext.update(ext_over)
    return {"project": {"seed": 12345}, "data": {"return_type": "log", "frequency": "D", "trading_asset": "X"},
            "model": {"k_regimes": 3}, "rolling": {"reestimation_every": 5},
            "evaluation": {"periods_per_year": "auto", "periods_per_year_by_frequency": {"D": 252, "W": 52, "M": 12},
                           "oos_start": None, "oos_end": None},
            "risk_free": {"source": "constant", "annual_rate": 0.02},
            "strategy": {"threshold": 0.5, "exposure_in": 1.0, "exposure_out": 0.0, "delay": 1, "transaction_cost_bp": 10,
                         "exit_rule": "stress_only"},
            "benchmark_naive": {"short_window": 20, "long_window": 100, "ratio_threshold": 1.0, "exposure_in": 1.0, "exposure_out": 0.0},
            "inference": {"block_length": 20, "n_boot": 200, "ci_level": 0.95, "chunk": 100},
            "extension_cible_vol": ext}


@pytest.fixture(scope="module")
def sim():
    ret, regimes, params = _marche()
    return ret, regimes, params, executer(ret, regimes, params, _cfg())


def test_simulation_dates_et_tableaux(sim):
    ret, regimes, params, out = sim
    assert out["net"].shape == (len(regimes) - 1, 6) and out["net"].index[0] == regimes.index[1]
    assert out["expositions"].index.equals(out["net"].index)                        # mêmes dates pour toutes les stratégies
    assert set(out["table"].index) == {"markov_cible", "ewma_cible", "volcourte_cible", "binaire_a", "buy_hold", "bh_melange"}
    assert set(out["bootstrap"]["b"]) == {"ewma_cible", "volcourte_cible", "buy_hold", "binaire_a"}
    assert set(out["sensibilites"]["variante"]) == {"Base", "cible 8%", "cible 12%", "bande 0 pts", "bande 5 pts", "bande 20 pts"}
    assert out["sensibilites"].query("variante == 'Base'").shape[0] == 3


def test_simulation_exposition_dans_0_plafond_et_bande_respectee(sim):
    ret, regimes, params, out = sim
    e = out["expositions"][["markov_cible", "ewma_cible", "volcourte_cible"]]
    assert (e >= 0).all().all() and (e <= 1.0 + 1e-12).all().all()                   # aucun levier, jamais négatif
    ws = out["w_star"].shift(1).reindex(e.index)                                      # w* décidé en t-1, appliqué en t
    for k, kk in (("markov_cible", "markov"), ("ewma_cible", "ewma"), ("volcourte_cible", "volcourte")):
        assert ((e[k] - ws[kk]).abs() <= 0.10 + 1e-12).all()
    assert out["table"].loc["buy_hold", "expo_moyenne"] == 1.0
    assert out["expositions"]["bh_melange"].nunique() == 1


def test_simulation_delai_exposition_en_t_est_le_signal_de_t_moins_1(sim):
    ret, regimes, params, out = sim
    from msproj.cible_vol import expositions
    held, _ = expositions(out["previsions"], _cfg()["extension_cible_vol"], 252)
    attendu = held["markov"].shift(1).reindex(out["expositions"].index)
    np.testing.assert_array_equal(out["expositions"]["markov_cible"].to_numpy(), attendu.to_numpy())


def test_simulation_le_ciblage_rapproche_la_vol_realisee_de_la_cible(sim):
    ret, regimes, params, out = sim
    t = out["table"]
    assert t.loc["buy_hold", "ann_vol"] > 0.15
    assert abs(t.loc["markov_cible", "ann_vol"] - 0.10) < abs(t.loc["buy_hold", "ann_vol"] - 0.10)
    assert t.loc["markov_cible", "ann_vol"] < t.loc["buy_hold", "ann_vol"]
    assert t.loc["bh_melange", "ann_vol"] == pytest.approx(0.10, abs=2e-4)           # calibré après coup : vol = cible
    assert t.loc["markov_cible", "cout_annuel"] > 0 and t.loc["bh_melange", "cout_annuel"] == 0


def test_simulation_calibration_et_qlike_du_vrai_modele(sim):
    ret, regimes, params, out = sim
    c = out["calibration"]
    assert abs(c.loc["markov", "racine_moyenne_carres"] - 1.0) < 0.05                # prévision correcte : E[r^2 / v] = 1
    assert c.loc["markov", "qlike_moyen"] <= c["qlike_moyen"].min() + 1e-12           # le vrai modèle a la plus petite perte moyenne
    assert (out["tests"]["moyenne"] < 0).all()                                       # QLIKE(Markov) - QLIKE(autre) < 0


def test_simulation_la_matrice_transposee_est_detectee_par_la_perte():
    ret, regimes, params = _marche()
    faux = ParametresRegimes(params.dates, params.mu, params.sigma2, np.transpose(params.P, (0, 2, 1)))
    # P_SIM transposée a des colonnes qui ne somment pas à 1 : refusée d'emblée par la validation
    with pytest.raises(ValueError, match="transpos"):
        executer(ret, regimes, faux, _cfg(), bootstrap=False, sensibilites=False)


def test_executer_refuse_les_rendements_simples():
    ret, regimes, params = _marche()
    cfg = _cfg()
    cfg["data"]["return_type"] = "simple"
    with pytest.raises(ValueError, match="log"):
        executer(ret, regimes, params, cfg, bootstrap=False, sensibilites=False)