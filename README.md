# Régimes de volatilité Markov-switching sur le S&P 500 : une évaluation hors échantillon (1997-2026)

Projet de Financial Econometrics, Master in Financial Engineering, Africa Business School (UM6P).
Auteur : **Brivel HONVOU**

## Question étudiée

Un modèle à changements de régime markoviens (Hamilton, 1989), estimé **sans regarder le futur**, permet-il de réduire le risque d'une exposition au S&P 500 et d'en améliorer la performance ajustée du risque ? On le compare à une règle naïve fondée sur la volatilité et au buy & hold.

## Méthode

**Données.** Indice ^GSPC en clôtures quotidiennes depuis 1990 (indice de prix, sans dividendes). Taux sans risque : T-Bill 3 mois (^IRX). Le VIX est téléchargé à titre complémentaire, il n'est pas utilisé pour trader. Période d'évaluation : du 28/11/1997 au 09/10/2026, soit 7 260 jours.

**Modèle.** `MarkovRegression` de statsmodels avec **K = 3 régimes**. La moyenne et la variance changent selon le régime, sans terme autorégressif. Les régimes sont triés par variance : le premier est le régime calme, le dernier le régime de stress.

**Estimation hors échantillon.**
- Fenêtre glissante de 2 000 jours, ré-estimation tous les 5 jours, soit 1 453 ré-estimations : 1 417 convergent dès le premier essai, 36 sont rattrapées par des graines de secours, aucune n'échoue.
- Entre deux ré-estimations, les paramètres restent gelés et le filtre est mis à jour chaque jour.
- Seules les **probabilités filtrées** P(S_t | information jusqu'à t) sont utilisées. Les probabilités lissées, qui utilisent le futur, ne servent jamais.

**Règle d'exposition (fixée avant les résultats).**
- Sortie du marché si P(stress) > 0,5. Le capital placé hors marché rapporte le T-Bill.
- Une décision prise en t s'applique au rendement de t+1.
- Coût de transaction : 10 pb sur le montant échangé. Les trois stratégies sont traitées exactement de la même façon.

**Comparaisons.**
- Règle naïve : sortie si la volatilité sur 20 jours dépasse la volatilité sur 100 jours (seuil 1,0).
- Buy & hold.

**Inférence.**
- Bootstrap par blocs circulaires appariés : blocs de 20 jours, 5 000 réplications, intervalles de confiance à 95 %.
- Test de Diebold-Mariano avec correction HAC (Newey-West).
- Aucune règle n'a été choisie ni modifiée d'après la performance hors échantillon. Toutes les variantes sont rapportées.

## Résultats principaux

Performances nettes de coûts (10 pb), règle de base, 7 260 jours :

| Stratégie | Rendement géom. | Volatilité | Sharpe net | Max drawdown | Temps hors marché |
|---|---|---|---|---|---|
| Markov-switching K = 3 | 5,50 % | 12,48 % | 0,32 | -50,2 % | 23,5 % |
| Règle naïve (vol 20 j / 100 j) | 2,67 % | 11,82 % | 0,10 | -61,5 % | 40,7 % |
| Buy & hold | 7,58 % | 19,20 % | 0,37 | -56,8 % | 0 % |
| Markov-switching K = 2 (robustesse) | 5,42 % | 9,91 % | 0,37 | -20,6 % | 36,9 % |

**Tests (bootstrap apparié).**
- **Volatilité, Markov moins B&H : -6,72 points**, IC [-8,81 ; -4,85], p = 0,0002.
- Sharpe, Markov moins B&H : -0,05, IC [-0,30 ; +0,21], p = 0,74.
- Sharpe, Markov moins naïf : +0,22, IC [-0,07 ; +0,52], p = 0,15.

**Lecture.**
- Le modèle réduit la volatilité d'environ un tiers, et cette réduction est significative.
- Le Sharpe net est statistiquement indiscernable de celui du buy & hold : il n'y a pas de gain de rendement.
- L'avantage sur la règle naïve n'est pas significatif et dépend du seuil choisi pour cette règle.
- Les résultats varient fortement selon la sous-période. Sharpe Markov / B&H : 1998-2007 : -0,27 / 0,13 ; 2008-2016 : 0,58 / 0,32 ; 2017-2026 : 0,65 / 0,66.

![Régimes estimés](outputs/figure1_regimes.png)
![Performance cumulée](outputs/figure2_performance.png)

## Robustesse

Sharpe net de chaque variante, changée une à la fois :

| Variante | Sharpe net |
|---|---|
| Base (sortie si P(stress) > 0,5) | 0,32 |
| Sortie si régime « non calme » | 0,06 |
| Seuil 0,3 / 0,7 | 0,41 / 0,23 |
| Délai d'exécution de 2 jours | 0,37 |
| Coûts de 5 pb / 20 pb | 0,36 / 0,25 |
| Règle naïve, seuil 1,2 / 1,5 | 0,27 / 0,35 |

**Choix de K** (BIC sur 30 fenêtres identiques). K = 3 l'emporte 20 fois, K = 4 7 fois et K = 2 3 fois. Les régimes de K = 4 sont instables : dans 14 fenêtres sur 30, un régime pèse moins de 5 %.

## Extension : cible de volatilité

Le modèle sert ici à **prévoir le risque du lendemain**.
- On calcule d'abord π(t+1|t) = P · π(t|t), puis on en déduit la variance prévue du mélange de régimes.
- L'exposition est progressive : w = min(1 ; 10 % / volatilité prévue), avec une bande de non-échange de 10 points, sans levier.
- La qualité de la prévision est comparée à celle d'une EWMA (λ = 0,94) et d'une volatilité sur 20 jours. On utilise la perte QLIKE et le test de Diebold-Mariano.

Le protocole a été figé le 16 octobre 2026, avant tout calcul (`docs/extension_cible_vol.md`). Les résultats se trouvent dans `outputs/cible_vol_*.csv` et `outputs/figure6_vol_cible.png`.

## Structure du dépôt

```
config.yaml   tous les paramètres (aucune valeur en dur dans le code)
src/msproj/   modules : données, modèle, filtre glissant, stratégie, métriques, inférence, prévision de volatilité
scripts/      un script par étape du projet
tests/        tests unitaires (pytest)
outputs/      tableaux CSV et figures
docs/         règles figées, protocoles, audits
data/         données en cache (S&P 500, VIX, taux sans risque)
```

## Reproduire les résultats

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m pytest -q

python scripts\lancer_boucle_oos.py --essai 20   # mesure le temps et projette la durée totale
python scripts\lancer_boucle_oos.py              # boucle hors échantillon complète (plusieurs heures)
python scripts\evaluer_strategies.py --figures png
python scripts\inference_oos.py
python scripts\robustesse_J34a.py
python scripts\selection_K.py
python scripts\extension_cible_vol.py
python scripts\audit_J20.py
```

Tous les paramètres se modifient dans `config.yaml` ou en ligne de commande avec `--set clé=valeur`. Sous Windows, en cas d'erreur OpenBLAS « Memory allocation failed », il faut fixer `OPENBLAS_NUM_THREADS=1`.

## Limites

- L'indice utilisé est un indice de prix : les dividendes ne sont pas réinvestis. L'exécution se fait au cours de clôture, sans impact de marché.
- Le modèle suppose des rendements normaux dans chaque régime et des transitions constantes dans une fenêtre. Le régime de « stress » est défini relativement à chaque fenêtre.
- L'étude porte sur une seule série, dominée par quelques crises. La puissance des tests sur le Sharpe est faible (IC d'environ ± 0,25).
- L'incertitude sur le choix de K et sur la longueur de la fenêtre n'est pas intégrée dans les tests.
