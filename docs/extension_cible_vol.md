# Extension : dimensionnement par cible de volatilité (K=3)
**Protocole figé le 16 octobre 2026, AVANT tout calcul de prévision ou de performance de l'extension.**
Paramètres sauvegardés : outputs/parametres_oos_K3.csv (1453 ré-estimations, identiques à la boucle OOS : écart de vraisemblance 9e-13, probabilités re-filtrées à 2,2e-16 près).

## 1. Question
La prévision de variance du modèle de Markov (K=3) est-elle meilleure que celles de méthodes simples, et un portefeuille dimensionné avec elle tient-il mieux un budget de risque ?

## 2. Prévisions de la variance de r(t+1), annualisée par x252, calculées avec l'information jusqu'à la clôture de t
- **Markov** : pi(t+1|t) = P · pi(t|t) (P : colonne j = P(S_t = i | S_(t-1) = j), convention statsmodels ; pi(t|t) = probabilités filtrées existantes ; paramètres de la dernière ré-estimation <= t, gelés).
  Variance = somme_k pi_k (sigma2_k + mu_k^2) - (somme_k pi_k mu_k)^2.
- **EWMA** : v(t+1|t) = 0,94 v(t|t-1) + 0,06 r(t)^2 ; initialisation : variance empirique des 250 premiers rendements (1990) ; lambda = 0,94 (valeur RiskMetrics), non calibré.
- **Volatilité 20 j** : variance empirique (ddof = 1) des 20 derniers rendements.
Tous sur les rendements logarithmiques, mêmes dates cibles : les 7260 jours d'évaluation.

## 3. Règle de dimensionnement
w*(t) = min(1 ; 0,10 / volatilité prévue annualisée). Aucun levier. Le reste est placé au T-bill 3 mois.
Bande de non-échange : l'exposition détenue ne change que si |w*(t) - exposition détenue| > 0,10, sinon elle est conservée. À la première date, exposition = w*.
Exposition fixée à t, appliquée au rendement de t+1 (délai 1) ; coût 10 pb x |variation d'exposition| ; mêmes dates, même taux sans risque que le travail principal.

## 4. Tests (fixés a priori)
- **Test principal : qualité de la prévision.** Perte QLIKE L = r^2 / v + ln v (r^2 sert d'indicateur de variance). Test de Diebold-Mariano à variance HAC (Bartlett, 10 retards) sur le différentiel de pertes : Markov contre EWMA, Markov contre vol 20 j. Deux tests, seuil de 2,5 % chacun (bilatéral).
- Calibration : écart-type de r(t+1) / racine(v) (proche de 1 si bien calibré), pour chaque prévision.
- **Résultats secondaires (descriptifs, avec bootstrap apparié par blocs de 20 j, 5000 rééchantillons) :** volatilité réalisée, écart annuel moyen à la cible (volatilité réalisée par année civile), nombre d'années avec volatilité > 1,2 x cible, Sharpe net, drawdown, exposition moyenne, rotation, coûts. Comparaisons : Markov-cible contre EWMA-cible, vol20-cible, buy & hold, règle binaire (a).
- Référence descriptive seulement : buy & hold mélangé au T-bill, calibré après coup sur la volatilité de la stratégie (pondération non figée a priori).

## 5. Sensibilités déclarées (une à la fois, rapportées toutes)
Cible 8 % et 12 % ; bande 0, 5 et 20 points. Rien d'autre, aucun changement après résultats.

## 6. Limites annoncées d'avance
Lois normales par régime ; incertitude d'estimation des paramètres ignorée ; instabilité de K=3 dans certaines fenêtres ; plafond à 100 % : exposition maximale dans les années calmes, donc volatilité réalisée sous la cible ; r^2 comme indicateur de variance ; prévision sur les rendements logarithmiques, métriques de performance sur les rendements simples ; une seule série historique.

## 7. Références (à vérifier avant citation)
Patton (2011) pour la perte QLIKE ; Moreira et Muir (2017) et les critiques sur la gestion à volatilité contrôlée ; RiskMetrics (J.P. Morgan, 1996) pour l'EWMA ; Diebold et Mariano (1995).

# Extension « cible de volatilité » (K=3) : protocole figé

**Date de figement : 16 octobre 2026, AVANT tout calcul de prévision.**
Aucune valeur ci-dessous n'est modifiée d'après un résultat. Les sensibilités sont des déclarations de robustesse, toutes rapportées.

## 1. Idée
Le modèle Markov-switching (K=3) sert de **prévision du risque de demain**. L'exposition est progressive :

    w(t) = min( 1 ; cible / volatilité prévue annualisée pour t+1 )

## 2. Temps et prévision
- À la clôture de t : probabilités filtrées pi(t|t) (déjà utilisées, jamais lissées).
- On ne filtre pas t+1, on le PRÉVOIT : `pi(t+1|t) = P · pi(t|t)`.
  Convention statsmodels : P[i,j] = P(S_t=i | S_(t-1)=j), la colonne j de P est une loi de transition.
  Exemple de contrôle : pi(t|t) = (0,10 ; 0,20 ; 0,70), régimes persistants -> pi(t+1|t) = (0,110 ; 0,220 ; 0,670).
- Variance prévue (mélange de normales, paramètres de la dernière ré-estimation <= t) :
  `v = somme_k pi_k (sigma2_k + mu_k^2) - (somme_k pi_k mu_k)^2`, annualisée x252.
- Exposition fixée à t, appliquée au rendement de t+1. Première date cible : 1997-11-28.
- Paramètres : `outputs/parametres_oos_K3.csv` (ordre de RANG : `mu_<a>`, `sigma2_<a>`, `p_<a>_<b>`).

## 3. Concurrents (même traitement, mêmes 7260 dates)
- **EWMA** : `v(t+1|t) = 0,94 · v(t|t-1) + 0,06 · r(t)^2`. Initialisation : variance des 250 premiers rendements. Lambda non calibré.
- **Vol 20 j** : variance empirique (ddof=1) des 20 derniers rendements.
- Rendements log.

## 4. Règle
- Cible 10 %, plafond 100 % (aucun levier), le reste au T-bill 3 mois (même taux que le reste du projet).
- Bande de non-échange de 10 points : on ne change l'exposition détenue que si l'écart avec w* dépasse 0,10. Première date : exposition = w*.
- Coût 10 pb x |variation d'exposition|, délai 1. Traitement identique à `strategy.py` / `evaluation.py` pour toutes les stratégies.

## 5. Test principal : qualité de prévision
- Perte QLIKE : `L = r^2 / v + ln v` (v : variance prévue pour le jour du rendement r).
- Diebold-Mariano HAC (10 retards) sur le différentiel de perte : Markov contre EWMA ; Markov contre vol 20 j.
- Deux tests, seuil 2,5 % chacun.
- Calibration : écart-type de r / racine(v), attendu proche de 1.

## 6. Résultats secondaires (descriptifs, bootstrap apparié, blocs 20 j, 5000)
Volatilité réalisée ; écart annuel moyen à la cible (par année civile) ; nombre d'années avec vol > 1,2 x cible ; Sharpe net ; drawdown ; exposition moyenne ; rotation ; coûts.
Comparaisons : EWMA-cible, vol20-cible, buy & hold, règle binaire (a).
Référence descriptive : buy & hold mélangé au T-bill, calibré APRÈS COUP (déclaré comme tel).

## 7. Sensibilités déclarées (une à la fois, rien d'autre)
Cible 8 % et 12 % ; bande 0, 5 et 20 points.

## 8. Limites annoncées
Normalité par régime ; incertitude d'estimation ignorée (paramètres gelés) ; K=3 instable dans certaines fenêtres ; plafond à 100 % (vol réalisée sous la cible dans les années calmes) ; r^2 comme indicateur de variance ; prévision en rendements log contre métriques en rendements simples ; une seule série.

## 9. Preuve exigée
- Formules démontrées (`docs/formules_cible_vol.md`).
- Tests à réponse connue, dont une SIMULATION d'un marché à paramètres connus : calibration de la prévision, et détection d'une matrice P transposée par erreur.
- Script d'audit : prévision à t inchangée si on supprime le futur ; recalcul indépendant par boucle explicite ; exposition en t = signal de t-1 ; métriques recalculées.

## 10. Idées étudiées et non retenues
VaR/ES conditionnel au régime ; couche de déploiement (coûts et santé du modèle).