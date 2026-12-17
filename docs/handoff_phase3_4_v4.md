# Fichier de passation : v4 (15 octobre 2026)

> À coller au début d'une nouvelle conversation. Levir (MFE, ABS-UM6P) travaille en français. Projet : régimes de volatilité Markov-switching (Hamilton 1989) sur le S&P 500, puis TEST HORS ÉCHANTILLON d'une règle d'exposition fondée sur les probabilités FILTRÉES contre une règle naïve (vol 20j/100j) et le buy & hold. Planning : planning_markov_switching.pdf (42 jours, arrêts obligatoires J3, J9, J15, J20).

## 1. Exigences permanentes
1. Tout est dynamique : `config.yaml` / `--set clé=valeur`, rien en dur.
2. Pour chaque étape : d'abord les commandes `New-Item`, puis le code complet avec chemin exact, puis les commandes PowerShell, puis les tests à lancer avant les gros calculs. Commentaires en français « comme si Levir l'avait écrit ».
3. Aucune nouvelle figure à chaque exécution : figures sur demande (`--figures png html`), noms fixes, non régénérées si à jour (empreinte sha1 + fichier `.sig`).
4. Un fichier de passation à la fin de chaque séance.
5. Justifier le choix de K=3 dans le rapport (voir §5).
6. **Comparaisons strictement valables** : mêmes dates, mêmes paramètres, mêmes conditions des deux côtés, jamais d'approximations. Les scripts de comparaison s'arrêtent si un contrôle échoue (`comparer_signaux.py`).
7. Aucune règle n'est choisie ni modifiée d'après la performance hors échantillon. Les variantes sont des DÉCLARATIONS de robustesse.

## 2. Décisions figées (docs/regle_figee_J15.md)
- K=3 régimes (moyenne et variance commutent, sans AR), statsmodels `MarkovRegression`, régimes triés par variance à chaque estimation (rang_0 calme ... dernier = stress).
- Fenêtre glissante 2000 j, ré-estimation tous les 5 j (1453 ré-estimations), paramètres gelés entre deux ré-estimations, filtre quotidien, probabilités FILTRÉES (jamais lissées ; vérifié dans model.py).
- Règle principale (a) `stress_only` : sortie si P(stress) > 0,5 ; (b) `not_calm` et seuils 0,3 / 0,7 en robustesse. Décision en t appliquée en t+1 (`strategy.delay` >= 1, garde-fou + test), coût 10 pb, traitement identique pour toutes les stratégies.
- Benchmark naïf figé a priori : ratio vol 20j / vol 100j, seuil 1,0.
- **A1 (12 oct., avant toute performance vue)** : non-convergence -> graines de secours (seed+1...+4, maxiter x2) ; on garde la première qui converge, sinon la meilleure vraisemblance.
- **A2 (13 oct., soir)** : les graines de secours s'appliquent aussi quand l'estimation PLANTE (LinAlgError, ValueError, FloatingPointError). Décidée après avoir vu 12 blocs K=2 échouer ("SVD did not converge") et après avoir vu des chiffres K=2 partiels et invalides ; la règle ne dépend pas de la performance. Aucun bloc K=3 n'avait planté : signaux K=3 inchangés (écart max 1,1e-16 avec la sauvegarde).

## 3. État du calcul
- **K=3 (base)** : 1453 ré-estimations, 1417 convergées du 1er coup, 36 rattrapées, 0 non convergée. Signaux : 7261 dates (1997-11-26 -> 2026-10-09), évaluation sur 7260 jours (1997-11-28 -> 2026-10-09).
  Fichiers : `outputs/probas_oos_filtrees.csv`, `outputs/journal_boucle_oos.csv`, sauvegardes `*_K3_sauvegarde.csv`.
- **K=2 (robustesse)** : 1453 ré-estimations, 1441 du 1er coup, 12 rattrapées par A2 (blocs du 2006-08-28 au 2007-01-23, vraisemblance continue avec les voisins), 0 non convergée. Fichiers : `outputs/probas_oos_K2.csv`, `outputs/journal_probas_oos_K2.csv`.
- Taux sans risque : T-bill 3 mois (^IRX, % annuel, /100/252, ffill ; 10 jours comblés) via `data/rf_tbill3m.csv`.
- ⚠ Relancer `lancer_boucle_oos.py` SANS `--reprendre` recalcule et écrase tout. Chaque variante a son journal (`journal_<nom du fichier de sortie>.csv`).
- `pytest` : 93 passed (13 oct.) ; 96 attendus avec les tests de A2 ; à confirmer après le ménage §6.

## 4. Résultats (nets, règle (a), seuil 0,5, 10 pb, 7260 jours)
| | Rend. géo. | Vol. | Sharpe net (brut) | Max DD | Hors marché | Chg/an | Coût/an |
|---|---|---|---|---|---|---|---|
| Markov K=3 | 5,50 % | 12,48 % | 0,32 (0,39) | -50,24 % | 23,5 % | 9,06 | 0,91 % |
| Markov K=2 (robustesse) | 5,42 % | 9,91 % | 0,37 (0,50) | -20,58 % | 36,9 % | 13,36 | 1,34 % |
| Naïf 20j/100j | 2,67 % | 11,82 % | 0,10 (0,20) | -61,54 % | 40,7 % | 11,59 | 1,16 % |
| Buy & hold | 7,58 % | 19,20 % | 0,37 | -56,78 % | 0 % | 0 | 0 |

**Audit J20 : clos.** 13/13 contrôles (K=3 et K=2) : pas de look-ahead côté stratégie, exposition en t = signal de t-1, métriques recalculées identiques, rf = CSV/100/252. Le filtre utilise `filtered_marginal_probabilities[-1]`.
- Hors-marché K=3 23,5 % = part des jours P(stress) > 0,5. Stress concentré sur 1998-2000, 2008, 2022 ; quasi nul en 2004-06, 2012-14, 2017, 2021.
- Pire drawdown K=3 : 1999-04 -> 2003-02, récupéré 2011-04 ; marché -39,8 % sur la même fenêtre, exposition moyenne 41 % : les jours hors marché ont été en moyenne des jours de hausse (constat descriptif, pas de modification de règle).

**Tests J30-J33** (bootstrap par blocs circulaires apparié, blocs 20 j, 5000 rééchantillons, IC 95 % ; Diebold-Mariano HAC 10 retards) :
- Markov - naïf : Sharpe +0,22 [-0,07 ; +0,52] p=0,15 ; vol +0,66 pt p=0,16 ; rend. géo +2,83 pts p=0,14 ; DM +2,80 %/an z=+1,49 p=0,14.
- Markov - buy & hold : Sharpe -0,05 [-0,30 ; +0,21] p=0,74 ; **vol -6,72 pts [-8,81 ; -4,85] p=0,0002** ; rend. géo -2,08 pts p=0,38 ; DM -3,02 %/an z=-1,36 p=0,17.
- Test principal = différence de Sharpe net (fixé a priori) ; vol et rendement secondaires.

**Robustesse J34-A (mêmes probabilités, sans ré-estimer ; Sharpe Markov)** : règle (b) 0,06 (hors marché 70,7 %, DD -24,8 %) ; seuil 0,3 : 0,41 (DD -39,5 %) ; seuil 0,7 : 0,23 (DD -59,0 %) ; délai 2 j : 0,37 (DD -45,5 %) ; coûts 5 pb : 0,36, 20 pb : 0,25 (naïf 0,00) ; naïf seuil 1,2 : Sharpe naïf 0,27 (hors marché 19,0 %), seuil 1,5 : 0,35 (5,4 %). Sans les 36 blocs rattrapés : Markov 0,33, naïf 0,13, B&H 0,38.
Sous-périodes (Sharpe Markov / B&H ; DD Markov / B&H) : 1998-2007 -0,27 / 0,13 ; -50,2 % / -49,1 % ; 2008-2016 0,58 / 0,32 ; -18,9 % / -53,3 % ; 2017-2026 0,65 / 0,66 ; -20,0 % / -33,9 %.

**K=3 contre K=2 (comparaison valable, mêmes 7260 jours)** : Sharpe -0,05 [-0,31 ; +0,20] p=0,71 ; vol +2,57 pts [+2,03 ; +3,15] p=0,0002 ; rend. géo +0,07 p=0,96 ; DM p=0,80 ; les deux décisions diffèrent 14,3 % des jours. K=2 = « stress » plus large (P moyenne 37 % contre 24 %).

## 5. Justification de K=3 (matière du rapport)
- Instantanés (`regimes_par_an.py`) : le régime « stress » est défini RELATIVEMENT à la fenêtre (vol du stress ~17-20 % dans les fenêtres calmes de la fin des années 1990, 42-54 % après 2008). K=3 est instable : un régime pèse moins de 5 % des jours dans 10 fenêtres sur 30 ; en 2023-2026 `rang_0` pèse 2-3 % et `rang_1` (~65-71 %) est le vrai calme.
- Sélection de K (`selection_K.py`, 1re ré-estimation de chaque année, 30 dates, mêmes fenêtres pour K=2,3,4 ; `controle_selection_K.py` : 59/60 cellules K=2/K=3 identiques aux journaux OOS, seule 2007-01-08 K=2 corrigée, vraisemblance 6190,76 -> 6357,31) :
  BIC gagné par K=2 : 3 fenêtres, K=3 : 20, K=4 : 7 ; AIC : K=4 : 23, K=3 : 7. ΔBIC vs K=3 : K=2 moyenne +59,0, médiane +41,1 ; K=4 moyenne -10,7, médiane +23,7. K=3 bat K=2 et K=4 dans 22 fenêtres chacun. K=2 devance K=3 en 2004, 2005, 2020, 2021, 2023-2026. En 2021 et 2023-2026, K=4 bat K=3 de 165 à 215 points de BIC.
  Régime < 5 % : K=2 0/30, K=3 10/30, K=4 14/30 ; durée minimale médiane 40,2 / 13,2 / 1,1 jours.
- Limites à déclarer : K=4 n'a qu'une estimation par cellule (non contrôlable) ; la cellule K=4 de 2000-01-05 a été estimée avec une autre graine après un plantage ; AIC/BIC mesurent l'ajustement en fenêtre, pas la qualité hors échantillon (usage heuristique).
- Formulation : K=3 est le plus petit nombre de régimes qui améliore nettement le BIC sur K=2 dans la majorité des fenêtres, sans fragmenter le marché en régimes de quelques jours comme K=4. Choix figé AVANT les résultats OOS ; pas « optimal ».

## 6. Formulation défendable des résultats
La règle fondée sur les probabilités filtrées réduit la volatilité d'environ un tiers de façon statistiquement significative, mais n'améliore pas le Sharpe net du buy & hold ; sa supériorité sur la règle naïve n'est pas significative et disparaît selon le seuil de celle-ci (hors marché 41 % par construction à 1,0). Performances très hétérogènes : mauvaises en 1998-2007, protectrices en 2008-2016, équivalentes au buy & hold en Sharpe depuis 2017 (rendement géométrique plus bas). Les drawdowns (un seul épisode dominant) sont descriptifs. K=2 et délai 2 j sont des déclarations de robustesse, pas des choix.

## 7. Prochaines étapes
1. Terminer le ménage (§7.6 de la v3) et confirmer `pytest` (96) et le tableau de base inchangé.
2. Vérifier : `docs/regle_figee_J15.md` contient A2 ; `docs/audit_J20.md` est à jour (réserves levées : filtre vérifié, variances par régime faites).
3. Option J34-B : fenêtre 3000 j et ré-estimation tous les 20 j NE SONT PAS faites ; elles ne sont comparables que si la base est recalculée sur les mêmes dates (`evaluation.oos_start`).
4. Rédaction J36-J42 : `docs/methodologie_modele_base.md`, justification de K=3 (§5), limites. Littérature à VÉRIFIER avant citation : Hamilton 1989, Hansen 1992, Garcia 1998 (tests de régimes), Ledoit & Wolf 2008 (test de la différence de Sharpe).

## 8. Notions techniques
- Convention statsmodels : P[i,j] = P(S_t=i | S_{t-1}=j) ; `rng=np.random.default_rng(seed)` ; paramètres nommés `sigma2[i]`, `const[i]`.
- Métriques sur rendements SIMPLES (expm1 des log-rendements) ; Sharpe = moyenne excédentaire / écart-type excédentaire x racine de 252 ; vol et rendement géo sur le net.
- Erreurs Windows : `MemoryError` (relances + blocs atomiques + `--reprendre`) ; OpenBLAS « Memory allocation failed » : `OPENBLAS_NUM_THREADS=1` avant l'import de numpy, sauvegarde après chaque estimation.
- Figure Plotly : axes x partagés (`matches`) -> réécrire `xaxis..xaxis5.range` ensemble.
- Blocs de config : `inference` (blocs 20, 5000, IC 0,95, sous-périodes), `robustesse.variantes`, `selection_k`.
- Commandes clés : `python scripts\lancer_boucle_oos.py [--set model.k_regimes=2 --sortie probas_oos_K2.csv] [--essai N] [--reprendre]` ; `python scripts\evaluer_strategies.py [--probas f] [--figures png html] [--forcer] [--suffixe X]` ; `python scripts\audit_J20.py [--probas f]` ; `python scripts\inference_oos.py` ; `python scripts\robustesse_J34a.py` ; `python scripts\selection_K.py [--reprendre]` ; `python scripts\controle_selection_K.py` ; `python scripts\regimes_par_an.py [--reprendre]` ; `python scripts\comparer_signaux.py --probas-b f --nom-a "K=3" --nom-b "K=2"` ; `python -m pytest -q`.