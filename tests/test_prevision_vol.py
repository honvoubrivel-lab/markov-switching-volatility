"""Tests de msproj.prevision_vol : réponses connues calculées à la main, recalcul par boucle explicite,
absence de look-ahead, et SIMULATION d'un marché à paramètres connus (calibration + détection d'une matrice transposée)."""
import numpy as np
import pandas as pd
import pytest
from msproj.prevision_vol import (ParametresRegimes, charger_parametres, parametres_en_vigueur, perte_qlike,
                                  prevision_pour_le_jour, prevision_variance_markov, prevoir_probas,
                                  valider_matrice_transition, variance_ewma, variance_melange, variance_vol_courte)

# Première ligne RÉELLE de outputs/parametres_oos_K3.csv (même colonnes, même format)
ENTETE = ("date_reestimation,converged,attempts,seed_used,loglik,ordre_0,ordre_1,ordre_2,theta__p[0->0],theta__p[1->0],"
          "theta__p[2->0],theta__p[0->1],theta__p[1->1],theta__p[2->1],theta__const[0],theta__const[1],theta__const[2],"
          "theta__sigma2[0],theta__sigma2[1],theta__sigma2[2],mu_0,sigma2_0,mu_1,sigma2_1,mu_2,sigma2_2,p_0_0,p_1_0,p_2_0,"
          "p_0_1,p_1_1,p_2_1,p_0_2,p_1_2,p_2_2")
LIGNE = ("1997-11-26,True,1,12345,7032.884824510936,2,1,0,0.9839799365069963,2.660347941256762e-10,0.027436322541650578,"
         "1.423147039734564e-10,0.6743451486345376,0.7007966936039689,0.000328908920480835,0.0007672983323370746,"
         "0.00012482614426811517,0.00012063521831689242,4.447489267291398e-05,7.152087946244638e-06,"
         "0.00012482614426811517,7.152087946244638e-06,0.0007672983323370746,4.447489267291398e-05,0.000328908920480835,"
         "0.00012063521831689242,0.2717669838543805,0.7007966936039689,0.027436322541650578,0.3256548510994276,"
         "0.6743451486345376,2.660347941256762e-10,0.01602006335068895,1.423147039734564e-10,0.9839799365069963")

# Exemple fait à la main : colonnes de P = lois de transition (chaque colonne somme à 1)
P_MAIN = np.array([[0.9, 0.1, 0.0],
                   [0.1, 0.8, 0.2],
                   [0.0, 0.1, 0.8]])


def test_prevoir_probas_exemple_main():
    pi = np.array([[0.10, 0.20, 0.70]])
    # pi'_0 = 0,9*0,1 + 0,1*0,2 + 0*0,7 = 0,11 ; pi'_1 = 0,1*0,1 + 0,8*0,2 + 0,2*0,7 = 0,31 ; pi'_2 = 0,1*0,2 + 0,8*0,7 = 0,58
    np.testing.assert_allclose(prevoir_probas(pi, P_MAIN)[0], [0.11, 0.31, 0.58], atol=1e-12)
    # avec la matrice transposée par erreur on obtiendrait (0,11 ; 0,24 ; 0,60) : le test distingue les deux
    faux = prevoir_probas(pi, P_MAIN.T / P_MAIN.T.sum(axis=0))[0]
    assert abs(faux[1] - 0.31) > 0.03


def test_variance_melange_exemple_main():
    pi = np.array([[0.11, 0.31, 0.58]])
    mu = np.array([[0.001, 0.0, -0.001]])
    s2 = np.array([[1e-4, 4e-4, 1e-3]])
    # somme pi sigma2 = 7,15e-4 ; somme pi mu^2 = 6,9e-7 ; (somme pi mu)^2 = (-4,7e-4)^2 = 2,209e-7
    assert variance_melange(pi, mu, s2)[0] == pytest.approx(7.154691e-4, rel=1e-12)


def test_variance_melange_un_seul_regime_et_formule_alternative():
    s2 = np.array([[1e-4, 4e-4, 9e-4]])
    mu = np.array([[0.0, 0.001, -0.002]])
    assert variance_melange(np.array([[0.0, 1.0, 0.0]]), mu, s2)[0] == pytest.approx(4e-4)
    rng = np.random.default_rng(1)
    pi = rng.dirichlet(np.ones(3), size=50)
    mus, s2s = rng.normal(0, 1e-3, (50, 3)), rng.uniform(1e-5, 1e-3, (50, 3))
    m = (pi * mus).sum(axis=1)
    alt = (pi * s2s).sum(axis=1) + (pi * (mus - m[:, None]) ** 2).sum(axis=1)   # variance intra + variance inter
    np.testing.assert_allclose(variance_melange(pi, mus, s2s), alt, rtol=1e-10)


def test_validation_refuse_matrice_mal_formee():
    asym = np.array([[0.9, 0.5, 0.0], [0.1, 0.5, 0.0], [0.0, 0.0, 1.0]])
    valider_matrice_transition(asym)                                  # colonnes à 1 : acceptée
    with pytest.raises(ValueError, match="transpos"):
        valider_matrice_transition(asym.T)                            # transposée : lignes à 1, colonnes non
    with pytest.raises(ValueError):
        valider_matrice_transition(np.array([[1.2, 0.0], [-0.2, 1.0]]))


def test_chargeur_ligne_reelle(tmp_path):
    f = tmp_path / "p.csv"
    f.write_text(ENTETE + "\n" + LIGNE + "\n", encoding="utf-8")
    p = charger_parametres(f)
    assert p.k == 3 and list(p.dates) == [pd.Timestamp("1997-11-26")]
    assert p.mu[0, 0] == 0.00012482614426811517 and p.sigma2[0, 0] == 7.152087946244638e-06
    assert p.sigma2[0, 2] == 0.00012063521831689242
    assert p.P[0, 1, 0] == 0.7007966936039689                       # p_1_0 = P(S_t = rang 1 | S_{t-1} = rang 0)
    np.testing.assert_allclose(p.P[0].sum(axis=0), 1.0, atol=1e-12)


def test_chargeur_refuse_regimes_non_tries(tmp_path):
    d = pd.read_csv(pd.io.common.StringIO(ENTETE + "\n" + LIGNE + "\n"))
    d["sigma2_0"], d["sigma2_2"] = d["sigma2_2"].iloc[0], d["sigma2_0"].iloc[0]
    d.to_csv(tmp_path / "p.csv", index=False)
    with pytest.raises(ValueError, match="triés"):
        charger_parametres(tmp_path / "p.csv")


def _params_deux_dates():
    P = np.array([[0.9, 0.2], [0.1, 0.8]])
    return ParametresRegimes(pd.DatetimeIndex(["2000-01-05", "2000-01-12"]),
                             np.array([[0.0, 0.0], [0.0, 0.0]]), np.array([[1e-4, 4e-4], [2e-4, 8e-4]]),
                             np.stack([P, P]))


def test_parametres_en_vigueur_derniere_reestimation_passee():
    p = _params_deux_dates()
    dates = pd.DatetimeIndex(["2000-01-05", "2000-01-11", "2000-01-12", "2000-01-20"])
    _, s2, _ = parametres_en_vigueur(p, dates)
    np.testing.assert_allclose(s2[:, 0], [1e-4, 1e-4, 2e-4, 2e-4])   # le jour même compte, jamais une date future
    with pytest.raises(ValueError, match="avant la première"):
        parametres_en_vigueur(p, pd.DatetimeIndex(["2000-01-04"]))


def test_ewma_valeurs_connues():
    r = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0], index=pd.bdate_range("2000-01-03", periods=5))
    v = variance_ewma(r, lam=0.5, n_init=3)
    assert v.iloc[:2].isna().all() and v.iloc[2] == pytest.approx(1.0)          # variance (ddof=1) de 1, 2, 3
    assert v.iloc[3] == pytest.approx(0.5 * 1.0 + 0.5 * 16.0)                   # 8,5
    assert v.iloc[4] == pytest.approx(0.5 * 8.5 + 0.5 * 25.0)                   # 16,75


def test_vol_courte_valeurs_connues():
    r = pd.Series([1.0, 2.0, 3.0, 4.0], index=pd.bdate_range("2000-01-03", periods=4))
    v = variance_vol_courte(r, 3)
    assert v.iloc[:2].isna().all() and v.iloc[2] == pytest.approx(1.0) and v.iloc[3] == pytest.approx(1.0)


def test_pas_de_look_ahead_ewma_et_vol_courte():
    rng = np.random.default_rng(3)
    r = pd.Series(rng.normal(0, 0.01, 600), index=pd.bdate_range("2000-01-03", periods=600))
    for f in (lambda x: variance_ewma(x, 0.94, 250), lambda x: variance_vol_courte(x, 20)):
        np.testing.assert_array_equal(f(r).iloc[:450].to_numpy(), f(r.iloc[:450]).to_numpy())   # supprimer le futur ne change rien


def test_prevision_pour_le_jour_decalage_d_un_jour():
    idx = pd.bdate_range("2000-01-03", periods=4)
    prev = pd.Series([10.0, 20.0, 30.0, 40.0], index=idx)
    out = prevision_pour_le_jour(prev, idx)
    assert np.isnan(out.iloc[0]) and out.iloc[1] == 10.0 and out.iloc[3] == 30.0       # la prévision du jour t sert au jour t+1


def test_qlike_valeur_connue():
    idx = pd.bdate_range("2000-01-03", periods=2)
    q = perte_qlike(pd.Series([0.1, -0.1], index=idx), pd.Series([0.01, 0.04], index=idx))
    assert q.iloc[0] == pytest.approx(1.0 + np.log(0.01)) and q.iloc[1] == pytest.approx(0.25 + np.log(0.04))
    with pytest.raises(ValueError):
        perte_qlike(pd.Series([0.1], index=idx[:1]), pd.Series([0.0], index=idx[:1]))


# ----------------------------------------------------------------------------------------------------------------------
# SIMULATION d'un marché à paramètres connus (K = 3, régimes qui tournent 0 -> 1 -> 2 -> 0)
# ----------------------------------------------------------------------------------------------------------------------
P_SIM = np.array([[0.6, 0.0, 0.4],       # P[a, b] = P(S_t = a | S_{t-1} = b) ; doublement stochastique : P.T est aussi une
                  [0.4, 0.6, 0.0],       # matrice « valide » pour valider_matrice_transition, seule la simulation la détecte
                  [0.0, 0.4, 0.6]])
MU_SIM = np.array([0.0004, 0.0, -0.0004])
S2_SIM = np.array([0.005, 0.010, 0.025]) ** 2


def _simuler(n=40000, seed=7):
    rng = np.random.default_rng(seed)
    s = np.zeros(n, dtype=int)
    for t in range(1, n):
        s[t] = rng.choice(3, p=P_SIM[:, s[t - 1]])
    return rng.normal(MU_SIM[s], np.sqrt(S2_SIM[s])), s


def _filtre_hamilton(r):
    """Filtre de Hamilton écrit à part, avec les VRAIS paramètres : pi(t|t) pour chaque t (boucle explicite)."""
    pi, out = np.ones(3) / 3, np.empty((len(r), 3))
    for t, x in enumerate(r):
        pred = P_SIM @ pi
        f = np.exp(-0.5 * (x - MU_SIM) ** 2 / S2_SIM) / np.sqrt(2 * np.pi * S2_SIM)
        pi = pred * f / (pred * f).sum()
        out[t] = pi
    return out


@pytest.fixture(scope="module")
def marche():
    r, s = _simuler()
    return r, _filtre_hamilton(r)


def test_simulation_calibration_de_la_prevision(marche):
    r, pi = marche
    pi_suiv = prevoir_probas(pi, P_SIM)
    v = variance_melange(pi_suiv, np.tile(MU_SIM, (len(r), 1)), np.tile(S2_SIM, (len(r), 1)))
    m = pi_suiv @ MU_SIM
    z = (r[1:] - m[:-1]) / np.sqrt(v[:-1])                           # rendement de t+1 centré et réduit par la prévision faite en t
    z = z[200:]                                                      # on écarte le début (filtre qui démarre)
    assert abs(np.mean(z ** 2) - 1.0) < 0.05
    assert abs(np.std(z) - 1.0) < 0.03


def test_simulation_detecte_la_matrice_transposee(marche):
    r, pi = marche
    mu, s2 = np.tile(MU_SIM, (len(r), 1)), np.tile(S2_SIM, (len(r), 1))
    idx = pd.bdate_range("2000-01-03", periods=len(r))

    def qlike_moyen(P):
        v = pd.Series(variance_melange(prevoir_probas(pi, P), mu, s2), index=idx)
        return perte_qlike(pd.Series(r, index=idx), prevision_pour_le_jour(v, idx)).iloc[200:].mean()

    juste, transposee = qlike_moyen(P_SIM), qlike_moyen(P_SIM.T)
    valider_matrice_transition(P_SIM.T)                              # elle passe la validation : seule la perte la trahit
    assert juste < transposee - 0.02
    # la prévision filtrée bat aussi une variance constante (sanity)
    v_cst = pd.Series(np.var(r), index=idx)
    assert juste < perte_qlike(pd.Series(r, index=idx), prevision_pour_le_jour(v_cst, idx)).iloc[200:].mean()


def test_wrapper_dataframe_et_recalcul_par_boucle_explicite(marche):
    r, pi = marche
    idx = pd.bdate_range("2000-01-03", periods=len(r))
    probas = pd.DataFrame(pi, index=idx, columns=["rang_0", "rang_1", "rang_2"])
    params = ParametresRegimes(pd.DatetimeIndex([idx[0]]), MU_SIM[None, :], S2_SIM[None, :], P_SIM[None, :, :])
    out = prevision_variance_markov(probas, params)
    for t in (0, 10, 777, 20000, len(r) - 1):                        # recalcul indépendant, sans numpy matriciel
        suiv = [sum(P_SIM[a, b] * pi[t, b] for b in range(3)) for a in range(3)]
        m = sum(suiv[a] * MU_SIM[a] for a in range(3))
        v = sum(suiv[a] * (S2_SIM[a] + MU_SIM[a] ** 2) for a in range(3)) - m ** 2
        assert out["variance"].iloc[t] == pytest.approx(v, rel=1e-12)
        for a in range(3):
            assert out[f"pi_suiv_{a}"].iloc[t] == pytest.approx(suiv[a], rel=1e-12)
    # supprimer le futur ne change pas la prévision de t
    court = prevision_variance_markov(probas.iloc[:5000], params)
    np.testing.assert_array_equal(out["variance"].iloc[:5000].to_numpy(), court["variance"].to_numpy())


def test_wrapper_refuse_probas_qui_ne_somment_pas_a_un():
    idx = pd.bdate_range("2000-01-03", periods=2)
    params = ParametresRegimes(pd.DatetimeIndex([idx[0]]), MU_SIM[None, :], S2_SIM[None, :], P_SIM[None, :, :])
    with pytest.raises(ValueError, match="somment"):
        prevision_variance_markov(pd.DataFrame([[0.5, 0.2, 0.2]] * 2, index=idx), params)