"""Tests de la boucle out-of-sample, sur données simulées et petites fenêtres (rapide)."""
import numpy as np
import pandas as pd
import pytest
from msproj.config import load_config
from msproj.data import load_prices
from msproj.returns import compute_returns
from msproj.rolling import rolling_filtered_probabilities

ARGS = ["data.source=synthetic", "data.synthetic.n_obs=700", "rolling.window_length=400",
        "rolling.min_obs=200", "rolling.reestimation_every=50", "model.search_reps=2"]


@pytest.fixture(scope="module")
def serie():
    cfg = load_config("config.yaml", ARGS)
    return cfg, compute_returns(load_prices(cfg).iloc[:, 0], "log")


def test_premiere_date_et_bornes(serie):
    cfg, r = serie
    p = rolling_filtered_probabilities(r, cfg)
    assert p.index[0] == r.index[cfg["rolling"]["window_length"] - 1]   # 1er signal à la fin de la 1re fenêtre
    assert p.index[-1] == r.index[-1]
    assert ((p >= 0) & (p <= 1)).all()


def test_max_steps_limite_les_reestimations(serie):
    cfg, r = serie
    c = load_config("config.yaml", ARGS + ["rolling.max_steps=2"])
    p = rolling_filtered_probabilities(r, c)
    assert len(p) == 2 * c["rolling"]["reestimation_every"]


def test_aucune_information_du_futur(serie):
    """Changer les données APRÈS la date T ne doit pas changer les signaux jusqu'à T."""
    cfg, r = serie
    T = 520
    p_ref = rolling_filtered_probabilities(r.iloc[: T + 1], cfg)
    r_mod = r.copy()
    r_mod.iloc[T + 1:] = r_mod.iloc[T + 1:] * 5.0                       # futur modifié violemment
    p_mod = rolling_filtered_probabilities(r_mod, cfg).loc[: r.index[T]]
    pd.testing.assert_series_equal(p_ref, p_mod, check_names=False)


def test_serie_trop_courte_refusee(serie):
    cfg, r = serie
    with pytest.raises(ValueError):
        rolling_filtered_probabilities(r.iloc[:100], cfg)


def test_regimes_rangs_somment_a_un_et_stress_est_la_derniere_colonne(serie):
    from msproj.rolling import rolling_filtered_regimes
    cfg, r = serie
    c = load_config("config.yaml", ARGS + ["rolling.max_steps=2"])
    reg = rolling_filtered_regimes(r, c)
    assert reg.shape[1] == c["model"]["k_regimes"]
    assert reg.sum(axis=1).round(6).eq(1.0).all()                    # probabilités de tous les régimes : somme = 1
    p = rolling_filtered_probabilities(r, c)                         # version simple = dernière colonne
    pd.testing.assert_series_equal(reg.iloc[:, -1], p, check_names=False)


def test_reprise_donne_le_meme_resultat_qu_un_calcul_continu(serie, tmp_path):
    """Interrompre puis reprendre ne doit rien changer au résultat."""
    from msproj.rolling import rolling_filtered_regimes
    cfg, r = serie
    fichier = tmp_path / "ckpt.csv"
    complet = rolling_filtered_regimes(r, load_config("config.yaml", ARGS + ["rolling.max_steps=4"]))
    # 1) calcul interrompu après 2 ré-estimations (sauvegarde à chaque ré-estimation)
    rolling_filtered_regimes(r, load_config("config.yaml", ARGS + ["rolling.max_steps=2"]),
                             checkpoint=fichier, checkpoint_every=1)
    assert fichier.exists()
    # 2) reprise jusqu'à 4 ré-estimations
    repris = rolling_filtered_regimes(r, load_config("config.yaml", ARGS + ["rolling.max_steps=4"]),
                                      checkpoint=fichier, checkpoint_every=1, reprendre=True)
    pd.testing.assert_frame_equal(complet, repris, check_freq=False)


def test_memoire_saturee_une_fois_puis_ca_repart(serie, monkeypatch):
    """Une saturation mémoire ponctuelle est retentée et le résultat est identique à un calcul normal."""
    import msproj.rolling as R
    cfg, r = serie
    c = load_config("config.yaml", ARGS + ["rolling.max_steps=2"])
    normal = R.rolling_filtered_regimes(r, c)
    monkeypatch.setattr(R, "PAUSE_MEMOIRE_S", 0.0)
    vrai_fit, appels = R.fit_regime_model, {"n": 0}

    def fit_capricieux(*a, **k):
        appels["n"] += 1
        if appels["n"] == 1:
            raise MemoryError("Unable to allocate (test)")
        return vrai_fit(*a, **k)
    monkeypatch.setattr(R, "fit_regime_model", fit_capricieux)
    pd.testing.assert_frame_equal(normal, R.rolling_filtered_regimes(r, c), check_freq=False)


def test_bloc_echoue_puis_comble_par_la_reprise(serie, tmp_path, monkeypatch):
    """Un bloc définitivement en échec est absent (pas à moitié rempli) ; --reprendre le refait seul."""
    import msproj.rolling as R
    cfg, r = serie
    c = load_config("config.yaml", ARGS + ["rolling.max_steps=3"])
    complet = R.rolling_filtered_regimes(r, c)
    monkeypatch.setattr(R, "PAUSE_MEMOIRE_S", 0.0)
    vrai_fit, appels = R.fit_regime_model, {"n": 0}

    def fit_en_panne_au_2e_bloc(*a, **k):
        appels["n"] += 1
        if appels["n"] in (2, 3, 4, 5):                     # 4 essais du 2e bloc : tous échouent
            raise MemoryError("Unable to allocate (test)")
        return vrai_fit(*a, **k)
    monkeypatch.setattr(R, "fit_regime_model", fit_en_panne_au_2e_bloc)
    f = tmp_path / "c.csv"
    partiel = R.rolling_filtered_regimes(r, c, checkpoint=f, checkpoint_every=1)
    pas = c["rolling"]["reestimation_every"]
    assert len(partiel) == len(complet) - pas               # exactement un bloc manquant
    monkeypatch.setattr(R, "fit_regime_model", vrai_fit)
    repare = R.rolling_filtered_regimes(r, c, checkpoint=f, checkpoint_every=1, reprendre=True)
    pd.testing.assert_frame_equal(complet, repare, check_freq=False)

def _faux_fit(monkeypatch, R, graines_non_convergees):
    """Remplace fit_regime_model : les estimations dont la graine est dans la liste sont déclarées non convergées."""
    import dataclasses
    vrai = R.fit_regime_model

    def fit(y, mcfg, seed=None):
        fr = vrai(y, mcfg, seed=seed)
        return dataclasses.replace(fr, converged=False) if seed in graines_non_convergees else fr
    monkeypatch.setattr(R, "fit_regime_model", fit)


def test_graine_de_secours_rattrape_la_non_convergence(serie, tmp_path, monkeypatch):
    import msproj.rolling as R
    cfg, r = serie
    g = cfg["project"]["seed"]
    c = load_config("config.yaml", ARGS + ["rolling.max_steps=2", "rolling.fallback_seeds=3"])
    _faux_fit(monkeypatch, R, {g})                                   # la graine principale ne converge jamais
    j = tmp_path / "journal.csv"
    R.rolling_filtered_regimes(r, c, journal_path=j, checkpoint=tmp_path / "c.csv")
    jr = pd.read_csv(j, index_col=0)
    assert (jr["converged"]).all() and (jr["attempts"] == 2).all() and (jr["seed_used"] == g + 1).all()


def test_non_convergence_persistante_est_gardee_et_signalee(serie, tmp_path, monkeypatch):
    import msproj.rolling as R
    cfg, r = serie
    g = cfg["project"]["seed"]
    c = load_config("config.yaml", ARGS + ["rolling.max_steps=2", "rolling.fallback_seeds=2"])
    _faux_fit(monkeypatch, R, {g, g + 1, g + 2})                     # aucune graine ne converge
    j = tmp_path / "journal.csv"
    reg = R.rolling_filtered_regimes(r, c, journal_path=j, checkpoint=tmp_path / "c.csv")
    jr = pd.read_csv(j, index_col=0)
    assert len(reg) == 2 * c["rolling"]["reestimation_every"]       # le signal existe quand même (bloc non perdu)
    assert (~jr["converged"]).all() and (jr["attempts"] == 3).all()   # mais il est signalé dans le journal d'audit


def test_sans_graine_de_secours_comportement_inchange(serie, tmp_path, monkeypatch):
    import msproj.rolling as R
    cfg, r = serie
    c = load_config("config.yaml", ARGS + ["rolling.max_steps=1", "rolling.fallback_seeds=0"])
    _faux_fit(monkeypatch, R, {cfg["project"]["seed"]})
    j = tmp_path / "journal.csv"
    R.rolling_filtered_regimes(r, c, journal_path=j, checkpoint=tmp_path / "c.csv")
    assert (pd.read_csv(j, index_col=0)["attempts"] == 1).all()