# Règle figée (J15) — 12 octobre 2026

Document rédigé AVANT toute évaluation hors échantillon. Toute modification ultérieure doit être
datée, justifiée et signalée dans le rapport.

## Spécification
- Actif : S&P 500 (^GSPC), rendements logarithmiques journaliers. Données du 1990-01-02 à aujourd'hui.
- Modèle : Markov-switching (Hamilton 1989), K = 3 régimes, moyenne et variance par régime, sans AR.
- Étiquettes : régimes rangés par variance croissante à chaque estimation (calme < intermédiaire < stress).

## Information (anti look-ahead)
1. La décision en t n'utilise que la probabilité FILTRÉE P(S_t | r_1..r_t). La probabilité lissée est interdite.
2. Paramètres estimés sur une fenêtre glissante de 2000 jours se terminant à la date de réestimation.
3. Réestimation tous les 5 jours ; entre deux réestimations, paramètres figés et filtre mis à jour chaque jour.
4. Graine d'estimation fixe (project.seed). Non-convergences consignées, jamais masquées.

## Exécution
5. La décision prise en t s'applique au rendement de t+1 (delay = 1).
6. Coût de transaction : 10 bp par unité d'exposition modifiée, identique pour toutes les stratégies.
7. Règle naïve (volatilité réalisée 20j / 100j, ratio 1,0) traitée exactement pareil.

## Règle de décision
8. Règle principale (a) : sortie du marché (exposition 0) si P(stress) > 0,5, sinon exposition 1.
9. Robustesse (déclarées a priori) : seuils 0,3 et 0,7 ; règle (b) « non calme » = 1 − P(calme) ;
   K = 2 ; sous-périodes. Aucun seuil ni aucune règle n'est choisi sur les résultats OOS.

## Évaluation
10. Sharpe, volatilité annualisée, drawdown maximum, contre buy-and-hold et règle naïve.
11. Test : bootstrap par blocs (20 jours, 5000 tirages) et/ou Diebold-Mariano.

## Limites déclarées d'avance
- K = 3 choisi sur l'échantillon complet (look-ahead de spécification mineur).
- Taux sans risque provisoire (2 % constant) jusqu'au remplacement par des T-bills réels.
- AIC/BIC indicatifs (lois asymptotiques non standard sous Markov-switching).

## Amendement A1 — 12 octobre 2026 (avant toute évaluation de performance)
Constat : quelques ré-estimations (autour de 2001) n'atteignent pas la convergence en 200 itérations.
Règle ajoutée : jusqu'à 4 graines de secours (graine+1..+4, itérations x2) ; on garde la première estimation
convergée, sinon la plus vraisemblable, marquée non convergée. Journal d'audit : outputs/journal_boucle_oos.csv.
Portée : aucun effet sur les ré-estimations qui convergent du premier coup. Aucune performance n'avait été observée.


A2 (13 oct., soir) : les plantages d’estimation déclenchent les graines de secours.
Elle a été décidée après avoir constaté 12 blocs K=2 non calculés.
Des chiffres K=2 partiels, invalides, avaient été vus avant la décision.
La règle ne dépend pas de la performance, et elle ne modifie pas les signaux K=3.