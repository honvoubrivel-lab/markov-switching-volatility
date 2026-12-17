# Audit J20 (13 octobre 2026)

**Contrôles automatiques** : 13/13 réussis (scripts/audit_J20.py) : aucun jour manquant, exposition appliquée en t = signal de t-1,
règle naïve inchangée si on supprime le futur, taux sans risque = CSV/100/252, métriques recalculées de façon indépendante.

**Point (i)** : hors-marché Markov 23,48 % = part des jours P(stress) > 0,5. Stress quasi nul en 2004-06, 2012-14, 2017, 2021 ;
concentré sur 1998-2000, 2008, 2022. Hypothèse (non testée) : stress défini relativement à la fenêtre d'estimation.
**Point (ii)** : pire drawdown Markov −50,2 % (1999-04-12 → 2003-02-13, récupéré 2011-04-28) ; marché −39,8 % sur la même fenêtre,
exposition moyenne 41 % : les jours hors marché ont été en moyenne des jours de hausse. Constat descriptif, pas de modification de règle.
**Point (iii)** : seuil 0,5 figé ; 0,3 / 0,7 en robustesse (J34).
**Sensibilité (non retenue comme règle)** : delay=2 donne Sharpe Markov 0,37 (0,32 avec delay=1), naïf 0,15 (0,10) : à déclarer en J34.
**Benchmark naïf** : hors marché ~35-40 % des jours même en années calmes (seuil 1,0 mécanique) : seuils 1,2 / 1,5 à présenter en J34.
**À finir** : vérifier que model.py renvoie les probabilités filtrées ; journal sans variance par régime.

# Formules de l'extension « cible de volatilité » : énoncés, démonstrations, tests

Complète le protocole figé `docs/extension_cible_vol.md` (16 octobre 2026). Code : `src/msproj/prevision_vol.py`, `src/msproj/cible_vol.py`.
Chaque formule est suivie du test qui la vérifie. Les références de la littérature sont **à vérifier avant toute citation**.

## 0. Notation
- `y_t` : rendement logarithmique de l'actif ; `F_t` : information jusqu'à la clôture de t.
- `S_t` ∈ {0, …, K-1} : régime, chaîne de Markov d'ordre 1 (transitions constantes dans une fenêtre d'estimation) ; rang 0 = variance la plus faible.
- `P[a,b] = P(S_t = a | S_{t-1} = b)` : convention de statsmodels, reprise dans `parametres_oos_K3.csv` (colonnes `p_<a>_<b>`). **Chaque colonne somme à 1.**
- Sans AR : `y_t | S_t = a ~ N(mu_a, sigma2_a)`, et les `y_t` sont indépendants conditionnellement à la trajectoire des régimes.
- `pi(t|t)` : probabilités **filtrées** (jamais lissées) ; `pi(t+1|t)` : probabilités prévues.

## 1. Probabilités prévues : `pi(t+1|t) = P · pi(t|t)`
**Démonstration.** Par la loi des probabilités totales, `P(S_{t+1}=a | F_t) = Σ_b P(S_{t+1}=a | S_t=b, F_t) · P(S_t=b | F_t)`.
Sachant `S_t = b`, le régime `S_{t+1}` est indépendant de `y_1..y_t` : chaque `y_s` (s ≤ t) ne dépend de la trajectoire que par `S_s`,
et le futur d'une chaîne de Markov est indépendant de son passé sachant le présent. Donc `P(S_{t+1}=a | S_t=b, F_t) = P[a,b]`
et `pi_a(t+1|t) = Σ_b P[a,b] pi_b(t|t)`. ∎
**Conservation de la masse.** `1ᵀ P = 1ᵀ` (colonnes à 1), donc `Σ_a pi_a(t+1|t) = Σ_b pi_b(t|t) = 1`. Si l'on passait par erreur la transposée,
les colonnes ne sommeraient pas à 1 en général : `valider_matrice_transition` refuse ce cas. Une matrice **doublement stochastique** transposée passe
la validation : seul le test de simulation la détecte (la perte QLIKE se dégrade).
**Exemple fait à la main** (le même que dans les tests) : `P = [[0,9 ; 0,1 ; 0], [0,1 ; 0,8 ; 0,2], [0 ; 0,1 ; 0,8]]`, `pi(t|t) = (0,10 ; 0,20 ; 0,70)` :
`pi_0 = 0,9·0,10 + 0,1·0,20 = 0,11` ; `pi_1 = 0,1·0,10 + 0,8·0,20 + 0,2·0,70 = 0,31` ; `pi_2 = 0,1·0,20 + 0,8·0,70 = 0,58`. Somme 1. Avec `Pᵀ` on obtiendrait 0,24 pour `pi_1`.
(L'exemple chiffré du protocole, `(0,110 ; 0,220 ; 0,670)`, est seulement illustratif : il ne précise pas de matrice.)
Tests : `test_prevoir_probas_exemple_main`, `test_validation_refuse_matrice_mal_formee`, `test_simulation_detecte_la_matrice_transposee`.

## 2. Variance prévue (mélange de normales)
Sachant `S_{t+1} = a` et `F_t`, `y_{t+1} ~ N(mu_a, sigma2_a)` (paramètres gelés de la dernière ré-estimation ≤ t). La loi de `y_{t+1}` sachant `F_t` est donc
le mélange `Σ_a pi_a(t+1|t) N(mu_a, sigma2_a)`. Avec `m = Σ_a pi_a mu_a` :
`E[y_{t+1}|F_t] = m`, `E[y_{t+1}²|F_t] = Σ_a pi_a (sigma2_a + mu_a²)`, donc
**`v = Σ_a pi_a (sigma2_a + mu_a²) − m²`** (formule du protocole).
Forme équivalente (loi de la variance totale) : `v = Σ pi_a sigma2_a + Σ pi_a (mu_a − m)²` (variance intra + variance inter).
*Équivalence :* `Σ pi_a (mu_a − m)² = Σ pi_a mu_a² − 2m·Σ pi_a mu_a + m² = Σ pi_a mu_a² − m²`. ∎
Annualisation : `sigma_ann = racine(252 · v)` (rendements supposés i.i.d. d'un jour à l'autre, approximation standard).
Tests : `test_variance_melange_exemple_main` (valeur 7,154691e-4 calculée à la main), `test_variance_melange_un_seul_regime_et_formule_alternative` (les deux formes concordent),
`test_simulation_calibration_de_la_prevision`, `test_wrapper_dataframe_et_recalcul_par_boucle_explicite`.

## 3. Concurrents
- EWMA : `v(t+1|t) = λ v(t|t-1) + (1−λ) r_t²`, `λ = 0,94`, démarrée à la variance (ddof=1) des 250 premiers rendements (prévision faite à la 250e date). Rendements non centrés (RiskMetrics).
- Vol courte : variance empirique (ddof=1) des 20 derniers rendements.
- Ces deux séries n'utilisent que `r_1..r_t` : supprimer le futur ne les change pas (`test_pas_de_look_ahead_ewma_et_vol_courte`, contrôle d'audit n° 2).
Tests : `test_ewma_valeurs_connues` (1 ; 8,5 ; 16,75 à la main), `test_vol_courte_valeurs_connues`.

## 4. Du risque prévu à l'exposition
`w*_t = min(plafond ; cible / sigma_ann,t)`. Si `w* < plafond`, la volatilité du portefeuille vaut la cible : avec un taux sans risque connu à l'avance,
`R_p = w r + (1−w) rf` donc `Var(R_p | F_t) = w² Var(r | F_t)`, et `w · sigma_ann = cible`. Plafond 1 : jamais de levier, jamais d'exposition négative.
Tests : `test_poids_cible_valeurs_connues`, `test_volatilite_du_portefeuille_egale_la_cible_si_non_plafonne`.

## 5. Bande de non-échange
Règle : `h_t = w*_t` si `|w*_t − h_{t-1}| > bande`, sinon `h_t = h_{t-1}` ; `h` démarre à `w*` à la première date de décision (1997-11-26, la même pour les trois méthodes).
**Propriété 1 (écart borné).** `|h_t − w*_t| ≤ bande` pour tout t. *Preuve par récurrence :* à la première date l'écart est nul ; à chaque date, ou bien l'écart est ≤ bande (on garde `h`), ou bien on pose `h_t = w*_t` (écart nul). ∎
**Propriété 2 (la bande ne peut pas augmenter la rotation).** Soient `τ_1 < τ_2 < …` les dates de changement de `h`. Alors `Σ_i |h_{τ_i} − h_{τ_{i-1}}| = Σ_i |w*_{τ_i} − w*_{τ_{i-1}}| ≤ Σ_t |w*_t − w*_{t-1}|`
par l'inégalité triangulaire (chaque saut de `h` est majoré par la somme des variations de `w*` entre deux changements). ∎
Convention numérique : « dépasse » = strictement supérieur à `bande + 1e-12` (pour ne pas dépendre de l'arrondi des flottants : 0,60 − 0,50 vaut 0,09999999999999998).
Tests : `test_bande_exemple_main`, `test_bande_ecart_exactement_egal_a_la_bande_ne_change_pas`, `test_bande_proprietes_et_boucle_independante` (propriétés 1 et 2, boucle indépendante), `test_bande_dates_sans_poids_au_debut_et_trou_refuse`.

## 6. Chronologie et coûts
L'exposition décidée à la clôture de t est appliquée au rendement du **jour de bourse suivant** (`strategy.delay = 1`) ; le coût est `10 pb · |variation d'exposition|`. On appelle **la même fonction `strategy_returns`** que pour la règle binaire, le naïf et le buy & hold :
même délai, mêmes coûts, même taux sans risque. La première exposition est décidée le 1997-11-26 et appliquée le 1997-11-28 (le 27 novembre 1997 était Thanksgiving : bourse fermée).
`executer` recalcule la règle binaire (a) et le buy & hold avec les mêmes fonctions et **s'arrête** si le résultat diffère de `evaluation.evaluer` (comparaison valable ou rien).
Tests : `test_simulation_delai_exposition_en_t_est_le_signal_de_t_moins_1`, contrôles d'audit n° 3, n° 4 et n° 7.

## 7. Qualité de prévision : perte QLIKE
`L(proxy, v) = proxy / v + ln v`, avec `proxy = r²` et `v` la variance prévue pour ce jour-là (prévision faite au jour de bourse précédent).
**Elle est minimale en `v = sigma²`.** Si `E[proxy | F] = sigma²`, alors `E[L] = sigma²/v + ln v`, de dérivée `−sigma²/v² + 1/v` qui s'annule en `v = sigma²` ; la dérivée seconde `1/sigma⁴ > 0` y est positive : c'est un minimum. ∎
**Robustesse au bruit du proxy.** `L` est linéaire en `proxy` : si `proxy = sigma² + eps` avec `E[eps | F] = 0`, alors `E[L(proxy, v)] = E[L(sigma², v)]`. Le classement des prévisions ne dépend donc pas du bruit de `r²` (propriété bien connue de QLIKE ; à vérifier dans la littérature, Patton 2011 notamment, avant citation).
Biais : `E[r² | F] = sigma² + mu²`, de l'ordre de 0,2 % de `sigma²` avec des rendements quotidiens (c'est la limite « r² comme indicateur de variance » du protocole).
**Calibration.** Si `v = sigma²`, `E[r² / v] = 1` : la racine de la moyenne des carrés de `r/√v` vaut 1 ; le protocole demande l'écart-type de `r/√v` (très proche) : les deux sont écrits.
Tests : `test_qlike_valeur_connue`, `test_simulation_calibration_et_qlike_du_vrai_modele` (le vrai modèle a la plus petite perte moyenne).

## 8. Diebold-Mariano HAC
`d_t = L_Markov,t − L_autre,t` ; H0 : `E[d_t] = 0` ; **`d_t < 0` en moyenne = Markov meilleur**.
`stat = d̄ / racine(LRV / T)`, `LRV = γ_0 + 2 Σ_{j=1..10} (1 − j/11) γ_j`, `γ_j = (1/T) Σ_{t>j} (d_t − d̄)(d_{t-j} − d̄)` (noyau de Bartlett de Newey-West). Le noyau de Bartlett garantit `LRV ≥ 0`.
p-value bilatérale par la loi normale : `p = erfc(|stat| / √2)`. Décision : `p < 2,5 %` pour chacun des deux tests (Markov/EWMA, Markov/vol 20 j).
Valeurs à la main (`d = 1..5`) : retards 0 → `LRV = 2`, `stat = 3/√(2/5)` ; retard 1 → `γ_1 = 0,8`, `LRV = 2,8`.
Limite : la normalité asymptotique suppose des moments finis ; `r²/v` a des queues épaisses, donc l'approximation normale est moins fiable (à déclarer).
Tests : `test_dm_valeurs_connues_calculees_a_la_main`, `test_dm_recalcul_par_double_boucle`, `test_dm_taille_proche_du_nominal_sous_h0` (300 simulations sous H0 : écart-type de la statistique ≈ 1, rejet à 5 % entre 2 et 9 %), `test_dm_refuse_nan_et_serie_trop_courte`.

## 9. Bootstrap apparié (résultats secondaires, descriptifs)
Bootstrap par blocs **circulaires** de 20 jours, 5000 rééchantillons, mêmes indices tirés pour toutes les stratégies (comparaison appariée). Statistiques : Sharpe net, volatilité, rendement géométrique (mêmes formules que `performance_summary` : `test_bootstrap_stats_egales_a_performance_summary`).
IC à 95 % par percentiles (non studentisé) ; p-value par recentrage `p = (1 + #{|θ* − θ̂| ≥ |θ̂|}) / (B + 1)` (plancher 1/(B+1)). Aucune correction de multiplicité (résultats descriptifs).
Tests : `test_indices_blocs_circulaires`, `test_bootstrap_apparie_detecte_une_vraie_difference_et_pas_une_difference_nulle`.

## 10. Choix d'implémentation que le protocole ne fixait pas (déclarés AVANT tout calcul sur les données réelles)
1. Année civile retenue pour l'écart à la cible : au moins `annee_min_obs = 60` rendements (écarte 1997 et 2026, partielles). Écart annuel moyen = moyenne, sur les années retenues, de `|vol annuelle − cible|`.
2. « Année à volatilité excessive » : vol réalisée > `1,2 × cible` (protocole), sur les mêmes années retenues.
3. Bande : strictement supérieure, tolérance `1e-12`, et on change **jusqu'à `w*`** (pas à mi-chemin). Exprimée en points d'exposition (0,10 = 10 points).
4. Paramètres en vigueur à la date t : dernière ré-estimation datée **≤ t** (inclusivement), convention de la boucle OOS (blocs de 5 jours filtrés avec les paramètres estimés à la date de début du bloc). Garde-fou : une date de décision ne peut pas être à plus de `reestimation_every − 1` dates de la dernière ré-estimation (sinon un fichier de paramètres incomplet ferait utiliser de vieux paramètres en silence).
5. Les trois stratégies de ciblage démarrent leur bande à la même date (première date de probabilité filtrée), pas à leurs premières dates de prévision.
6. Bootstrap : paramètres du bloc `inference` (bloc 20, 5000, IC 0,95, chunk). Implémentation propre à l'extension, conforme à la description du projet ; `inference.py` n'a pas été fourni.
7. B&H mélangé au T-bill : poids constant déterminé par bissection pour que la volatilité réalisée sur la période d'évaluation soit exactement la cible. **Calibré après coup** : référence descriptive, pas une stratégie implémentable.
8. Prévision en rendements log, métriques en rendements simples (limite annoncée au protocole).
