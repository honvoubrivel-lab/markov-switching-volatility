# Fichier de passation : v5 (16 octobre 2026)

> À coller au début d'une nouvelle conversation. Levir (MFE, ABS-UM6P) travaille en français. Projet : régimes de volatilité Markov-switching (Hamilton 1989) sur le S&P 500, test HORS ÉCHANTILLON d'une règle d'exposition fondée sur les probabilités FILTRÉES contre une règle naïve et le buy & hold, puis extension « cible de volatilité » et rédaction d'un article en LaTeX (structure d'article scientifique financier). Résultats détaillés : docs/handoff_phase3_4_v4.md.

## 1. Exigences permanentes
1. Tout est dynamique : `config.yaml` / `--set clé=valeur`, rien en dur.
2. Pour chaque étape : d'abord les commandes `New-Item`, puis le code complet avec chemin exact, puis les commandes PowerShell, puis les tests à lancer avant les gros calculs. Commentaires en français « comme si Levir l'avait écrit ».
3. Figures sur demande seulement (`--figures png html`), noms fixes, non régénérées si à jour (sha1 + `.sig`).
4. Un fichier de passation à la fin de chaque séance.
5. **Comparaisons strictement valables** : mêmes dates, mêmes paramètres, mêmes conditions ; les scripts de comparaison s'arrêtent si un contrôle échoue. Jamais d'approximations.
6. **Aucune règle n'est choisie ni modifiée d'après la performance hors échantillon.** Les variantes sont des déclarations de robustesse, toutes rapportées.
7. Les calculs de l'extension doivent être **prouvables, corrects et documentés** : formules démontrées, tests à réponse connue, script d'audit, protocole daté avant résultats.
8. **Opérations réversibles** : Levir a peur de supprimer un fichier important. Sauvegarde ou quarantaine (`scripts/menage.py`, simulation par défaut, `--appliquer`, `--restaurer`) avant toute suppression.
9. Littérature à VÉRIFIER avant toute citation (aucune référence n'est considérée comme vérifiée).

## 2. Décisions figées et amendements (docs/regle_figee_J15.md)
- K=3 (moyenne et variance qui commutent, sans AR), statsmodels `MarkovRegression`, régimes triés par variance (rang_0 calme ... dernier = stress).
- Fenêtre glissante 2000 j, ré-estimation tous les 5 j (1453 ré-estimations), paramètres gelés entre deux, filtre quotidien, probabilités FILTRÉES (vérifié dans model.py : `filtered_marginal_probabilities[-1]`).
- Règle (a) : sortie si P(stress) > 0,5 ; (b) « non calme » et seuils 0,3 / 0,7 en robustesse. Décision en t appliquée en t+1 (`delay >= 1`, garde-fou + test), coût 10 pb, même traitement pour toutes les stratégies.
- Benchmark naïf figé : vol 20 j / vol 100 j, seuil 1,0 (hors marché ~41 %, donc faible par construction).
- A1 (12 oct.) : graines de secours en cas de non-convergence. A2 (13 oct., soir) : aussi en cas de plantage de l'estimation (décidée après avoir vu 12 blocs K=2 échouer, sans effet sur K=3).

## 3. État du calcul et des fichiers (dossier outputs)
- K=3 : `probas_oos_filtrees.csv` (7261 dates, 1997-11-26 -> 2026-10-09), `journal_boucle_oos.csv` (1453 ré-estimations : 1417 au 1er coup, 36 rattrapées, 0 non convergée) ; sauvegardes `*_K3_sauvegarde.csv` (écart max 1,1e-16).
- K=2 (robustesse) : `probas_oos_K2.csv`, `journal_probas_oos_K2.csv` (12 blocs rattrapés par A2).
- **`parametres_oos_K3.csv` (nouveau, 16 oct.)** : 1453 lignes (une par ré-estimation), calcul de 263 min. Colonnes : `date_reestimation, converged, attempts, seed_used, loglik` ; `ordre_<rang>` (numéro statsmodels du régime de rang <rang>) ; `theta__<nom>` (vecteur brut statsmodels) ; en ordre de RANG : `mu_<a>`, `sigma2_<a>`, `p_<a>_<b>` = P(S_t = rang a | S_(t-1) = rang b) (chaque colonne b somme à 1).
  **Preuve** (`scripts/verifier_parametres.py`) : estimations refaites identiques à la boucle (écart de vraisemblance 9,1e-13, graines et convergence identiques 1453/1453) ; 7261 probabilités re-filtrées à partir des paramètres = fichier existant à 2,2e-16 près ; 5 contrôles sur 5 (structure, dates, aucune date manquante).
- Scripts du projet (principaux) : `lancer_boucle_oos`, `evaluer_strategies`, `audit_J20`, `inference_oos`, `robustesse_J34a`, `selection_K`, `controle_selection_K`, `regimes_par_an`, `comparer_signaux`, `sauver_parametres_oos`, `verifier_parametres`, `menage`. Taux sans risque : `data/rf_tbill3m.csv` (^IRX).
- Ménage : 2 fichiers en quarantaine (`_a_supprimer`), résultats de base inchangés. `pipeline.py` / `run.py` introuvables ; clés de config inutilisées et stub `sharpe_difference_test` laissés en place (inoffensifs). Un seul bloc `risk_free` (csv).
- **À confirmer** : `python -m pytest -q` complet après ménage (96 attendus) ; A2 dans `docs/regle_figee_J15.md` ; `docs/audit_J20.md` rempli.

## 4. Résultats principaux (nets, règle (a), 10 pb, 7260 jours, détails dans la v4)
| | Géo. | Vol. | Sharpe net | Max DD | Hors marché |
|---|---|---|---|---|---|
| Markov K=3 | 5,50 % | 12,48 % | 0,32 | -50,24 % | 23,5 % |
| Naïf | 2,67 % | 11,82 % | 0,10 | -61,54 % | 40,7 % |
| Buy & hold | 7,58 % | 19,20 % | 0,37 | -56,78 % | 0 % |
| Markov K=2 (robustesse) | 5,42 % | 9,91 % | 0,37 | -20,58 % | 36,9 % |
- Tests (bootstrap blocs 20 j, 5000 ; DM-HAC 10 retards) : Sharpe Markov - naïf +0,22 [-0,07 ; +0,52] p=0,15 ; Markov - B&H -0,05 [-0,30 ; +0,21] p=0,74 ; **volatilité Markov - B&H -6,72 pts [-8,81 ; -4,85] p=0,0002**. K=3 vs K=2 : Sharpe -0,05 p=0,71, vol +2,57 pts p=0,0002.
- Robustesse : (b) Sharpe 0,06 (hors marché 70,7 %) ; seuil 0,3 : 0,41 ; 0,7 : 0,23 ; naïf 1,2 : 0,27, 1,5 : 0,35 ; délai 2 j : 0,37 ; coûts 5 pb : 0,36, 20 pb : 0,25. Sous-périodes (Sharpe Markov / B&H) : 1998-2007 -0,27 / 0,13 ; 2008-2016 0,58 / 0,32 ; 2017-2026 0,65 / 0,66.
- Sélection de K (30 dates, mêmes fenêtres, contrôlée) : BIC gagné par K=2 : 3, K=3 : 20, K=4 : 7 ; ΔBIC K=2 vs K=3 moyenne +59,0, médiane +41,1 ; K=4 meilleur en 2021 et 2023-2026 mais régimes instables (14/30 fenêtres avec un régime < 5 % ; durée minimale médiane 1,1 j).
- Lecture défendable : volatilité réduite d'environ un tiers de façon significative ; Sharpe net indiscernable du buy & hold ; supériorité sur le naïf non significative et dépendante du seuil du naïf ; résultats très hétérogènes selon la sous-période ; le stress est défini relativement à la fenêtre ; Sharpe brut 0,39 contre 0,37 pour le B&H : pas de marge de rendement.

## 5. Hypothèses du travail (à intégrer au rapport : tableau « hypothèse, rôle, vérification, effet si violée »)
Légende : [F] figé avant résultats, [M] hypothèse du modèle, [S] simplification/convention, [V] vérifiée, [L] limite à déclarer.
**Données** : 1 [S][L] indice de PRIX ^GSPC, dividendes non réinvestis ; 2 [S] clôtures quotidiennes, nettoyage `clean_prices` (à documenter) ; 3 [S] modèle sur rendements log, métriques sur rendements simples ; 4 [F] 1990-01-03 -> 2026-10-09 (9260 rendements), évaluation 1997-11-28 -> 2026-10-09 ; 5 [S] taux sans risque T-bill 3 mois /100/252, ffill 10 jours, le capital hors marché le rapporte sans coût ; 6 [S][L] marché liquide et divisible, exécution au cours de clôture, pas d'impact, pas de fiscalité, ni vente à découvert ni levier.
**Modèle** : 7 [M] normalité par régime ; 8 [M] pas d'AR ; 9 [M] chaîne de Markov d'ordre 1, transitions constantes dans une fenêtre ; 10 [F] K=3, moyenne et variance commutent ; 11 [M][L] tri par variance (stress relatif à la fenêtre) ; 12 [M] maximum de vraisemblance, optimum local possible, convergence vérifiée, A1/A2 ; 13 [M] paramètres stables sur 2000 j et 5 j gelés.
**Procédure OOS** : 14 [F] fenêtre 2000 j, pas 5 j ; 15 [F][V] paramètres estimés jusqu'à t0, probabilités filtrées, audit sans look-ahead ; 16 [F] K, fenêtre, pas, seuil non choisis sur la performance OOS.
**Règle** : 17 [F] (a) sortie totale si P(stress) > 0,5 ; 18 [F][S] décision en t appliquée à t+1 (exécution au cours de clôture, convention optimiste ; délai 2 j en sensibilité) ; 19 [F][S] coût 10 pb proportionnel sur le montant échangé ; 20 [F] même traitement pour les 3 stratégies.
**Benchmarks** : 21 [F] naïf 20/100, seuil 1,0 ; 22 [F] buy & hold.
**Mesures** : 23 [S] Sharpe = moyenne des excédents / écart-type x racine de 252 (i.i.d.) ; 24 [S] 252 j/an, rendement géométrique, drawdown sur richesse cumulée.
**Inférence** : 25 [F] test principal = différence de Sharpe net, autres secondaires, sans correction de multiplicité ; 26 [M][S] bootstrap par blocs circulaires de 20 j apparié, 5000, IC percentiles non studentisé, p-value par recentrage ; 27 [M][S] DM-HAC (Bartlett, 10 retards) sur le différentiel de rendement net ; 28 [L] une seule série, quelques crises dominantes, sous-périodes non indépendantes, puissance faible (IC du Sharpe ~ +/-0,25), incertitude sur K et la fenêtre non intégrée.
**Choix de K** : 29 [S][L] AIC/BIC heuristiques sur 30 dates, K=4 une seule estimation par cellule.
**Extension** : 30 [M] loi de demain = mélange de normales pondéré par pi(t+1|t) ; 31 [M] paramètres gelés de la dernière ré-estimation, incertitude d'estimation ignorée ; 32 [S] vol du portefeuille = exposition x vol du marché ; 33 [F] cible 10 %, plafond 100 %, bande 10 points, EWMA 0,94, vol 20 j ; 34 [S] QLIKE avec r^2 comme indicateur de variance.

## 6. Extension « cible de volatilité » (K=3) : protocole figé le 16 octobre 2026 (docs/extension_cible_vol.md), AVANT tout calcul de prévision
- **Idée** : le modèle sert de PRÉVISION DU RISQUE de demain, et l'exposition est progressive : `w = min(1 ; cible / volatilité prévue annualisée)`.
- **Temps** : à la clôture de t, filtre pi(t|t) (déjà utilisé) ; on ne filtre pas t+1, on le PRÉVOIT : `pi(t+1|t) = P · pi(t|t)` (colonne j de P = P(S_t=i | S_(t-1)=j), convention statsmodels ; exemple : pi(t|t) = (0,10 ; 0,20 ; 0,70) avec régimes persistants -> pi(t+1|t) = (0,110 ; 0,220 ; 0,670)). Variance prévue = `somme_k pi_k (sigma2_k + mu_k^2) - (somme_k pi_k mu_k)^2`, paramètres de la dernière ré-estimation <= t, annualisée x252. Exposition fixée à t, appliquée au rendement de t+1 ; première date cible 1997-11-28.
- **Concurrents** : EWMA `v(t+1|t) = 0,94 v(t|t-1) + 0,06 r(t)^2` (initialisation : variance des 250 premiers rendements ; lambda non calibré) ; variance empirique (ddof=1) des 20 derniers rendements. Rendements log, mêmes 7260 dates.
- **Règle** : cible 10 %, plafond 100 % (aucun levier), le reste au T-bill ; bande de non-échange 10 points (on ne change l'exposition détenue que si l'écart avec w* dépasse 0,10 ; première date : exposition = w*) ; coût 10 pb x |variation|, délai 1.
- **Test principal (qualité de prévision)** : perte QLIKE `L = r^2/v + ln v`, Diebold-Mariano HAC (10 retards) : Markov contre EWMA, Markov contre vol 20 j ; deux tests, seuil 2,5 % chacun ; calibration = écart-type de r/racine(v) (proche de 1).
- **Secondaire (descriptif, bootstrap apparié)** : volatilité réalisée, écart annuel moyen à la cible (par année civile), années avec vol > 1,2 x cible, Sharpe net, drawdown, exposition moyenne, rotation, coûts ; comparaisons contre EWMA-cible, vol20-cible, buy & hold, règle binaire (a) ; référence descriptive : B&H mélangé au T-bill calibré après coup.
- **Sensibilités déclarées (une à la fois)** : cible 8 % et 12 % ; bande 0, 5, 20 points. Rien d'autre.
- **Limites annoncées** : normalité par régime, incertitude d'estimation ignorée, K=3 instable dans certaines fenêtres, plafond (vol réalisée sous la cible dans les années calmes), r^2 indicateur de variance, prévision en rendements log vs métriques en rendements simples, une seule série.
- **Preuve exigée** : formules démontrées (docs) ; tests à réponse connue dont une SIMULATION d'un marché à paramètres connus (calibration de la prévision, et détection d'une matrice transposée par erreur) ; script d'audit (prévision à t inchangée si on supprime le futur, recalcul indépendant par boucle explicite, exposition en t = signal de t-1, métriques recalculées).
- Idées étudiées et non retenues : VaR/ES conditionnel au régime, couche de déploiement (coûts et santé du modèle). Piste ex ante : l'extension teste d'abord la qualité de prévision du risque (puissance bien supérieure au test du Sharpe).

## 7. Article LaTeX : plan proposé (à valider)
Résumé, mots-clés, JEL ; 1 Introduction ; 2 Revue de littérature ; 3 Données ; 4 Méthodologie (modèle, estimation glissante, règle, benchmarks, mesures, inférence, protocole et amendements, choix de K) ; 5 Résultats (régimes estimés, performance, tests, sous-périodes, drawdowns) ; 6 Robustesse ; **7 Extension : cible de volatilité** ; 8 Discussion et limites (inclut le tableau des hypothèses) ; 9 Conclusion ; annexes (estimation et A1/A2, audit, robustesse complète, sélection de K, reproductibilité). Tableaux générés automatiquement depuis les CSV (script d'export LaTeX). Figures sur demande : F1 performance cumulée (existe), F2 P(stress) dans le temps, F3 volatilité des régimes par fenêtre, F4 drawdowns, F5 delta BIC par date, F6 volatilité réalisée vs cible.
**À trancher par Levir** : langue (français ou anglais) ; titre (propositions : « Régimes de volatilité à changements de Markov et gestion de l'exposition : une évaluation hors échantillon sur le S&P 500 (1997-2026) » ou version anglaise) ; longueur (15-25 pages avec annexes) ; export automatique des tableaux (oui proposé) ; gabarit et consignes du professeur ; date de rendu.

## 8. Prochaines étapes
1. Enregistrer `docs/extension_cible_vol.md` (protocole ci-dessus), confirmer pytest (96) et A2 dans `docs/regle_figee_J15.md`.
2. Fournir `src/msproj/data.py` et `src/msproj/returns.py` (pour décrire exactement le nettoyage et la loi initiale du filtre dans la méthodologie).
3. Extension : bloc `extension_cible_vol` dans `config.yaml` (cible, plafond, bande, lambda, fenêtre, initialisation EWMA, sensibilités) ; module de prévision et de dimensionnement + tests (dont la simulation) ; script `scripts/extension_cible_vol.py` ; script d'audit ; document de formules ; premières exécutions.
4. Rédaction LaTeX : dossier `paper/` (main.tex, sections, tables générées, refs.bib), puis sections dans l'ordre du plan.
5. Vérifier la littérature avant de la citer : Hamilton 1989, Hansen 1992, Garcia 1998, Ang et Bekaert 2002, Ang et Timmermann 2012, Diebold et Mariano 1995, Newey et West 1987, Ledoit et Wolf 2008, Künsch 1989, Politis et Romano 1994, Patton 2011, Moreira et Muir 2017 (et critiques), RiskMetrics 1996.

## 9. Notions techniques
- Convention statsmodels : P[i,j] = P(S_t=i | S_(t-1)=j) ; paramètres `sigma2[i]`, `const[i]` ; `rng = np.random.default_rng(seed)`.
- Erreurs Windows : `MemoryError` (relances + blocs atomiques + `--reprendre`) ; OpenBLAS « Memory allocation failed » : `OPENBLAS_NUM_THREADS=1` avant l'import de numpy (option `--un-thread` des scripts concernés).
- `lancer_boucle_oos.py` SANS `--reprendre` recalcule et écrase tout ; chaque variante a son journal (`journal_<nom du fichier de sortie>.csv`).
- Commandes clés : `python scripts\evaluer_strategies.py [--probas f] [--figures png html] [--forcer] [--suffixe X]` ; `python scripts\audit_J20.py [--probas f]` ; `python scripts\comparer_signaux.py --probas-b f --nom-a "..." --nom-b "..."` ; `python scripts\menage.py [--appliquer | --restaurer]` ; `python -m pytest -q`.
