# M1–M4 : comparateur prédictif et validation de Φ

## Objectif

Comparer les quatre familles de modèles proposées sur une cible dynamique mesurée indépendamment : l'exposant de Lyapunov maximal estimé pour

\[x_{t+1}=\tanh(gWx_t).\]

Ce choix évite de prédire une variable construite à partir des mêmes descripteurs. Il ne valide pas l'observable BBP_obs, qui reste non définie.

## Modèles

- M1 : H + alpha_w + rho + r_eff
- M2 : Z + r_eff
- M3 : Z + H + alpha_w + rho + r_eff
- M4 : Z + alpha_w*rho + r_eff

Le rang effectif utilisé est le rang de participation des valeurs singulières. Le script exporte aussi le rang entropique pour analyse de sensibilité.

Le modèle de référence est une régression ridge standardisée. La moyenne et l'écart-type des variables sont calculés sur train uniquement. Le modèle est ajusté sur train uniquement.

## Validation externe

Le protocole est leave-one-generator-family-out (LOFO) :
- une famille entière est tenue à l'écart ;
- toutes les matrices de cette famille sont test ;
- aucune ligne de cette famille ne participe au scaling ni à l'ajustement ;
- le processus est répété pour chaque famille.

Ce protocole est plus strict qu'un split aléatoire par ligne. Les lignes issues d'une même matrice et de gains différents ne doivent jamais être réparties aléatoirement entre train et test.

Le script génère plusieurs valeurs de rho et alpha_w, plusieurs dimensions, graines et gains. La famille Jordan varie aussi son couplage hors diagonale en gardant les valeurs propres fixes.

## Test de frontière Phi

Le seuil est sélectionné sur les seules familles d'entraînement, en maximisant l'exactitude équilibrée. Il est ensuite évalué sur la famille tenue à l'écart.

Le script rapporte aussi, sans le réajuster, le score du seuil fixe revendiqué Phi_c=0.773. Ce score est un comparateur verrouillé, pas une validation de la valeur.

Le label est défini par lambda_1 > 10^-3 par défaut. Les cas proches de zéro sont fragiles. Il faut refaire l'analyse avec plusieurs seuils de Lyapunov et avec des trajectoires plus longues.

## Exécution

Commande standard :

`python scripts/rnn_model_selection.py --out results/model_selection --n 24 40 --seeds 0 1 2 3 4 5 6 7`

Test rapide du pipeline :

`python scripts/rnn_model_selection.py --out results/model_selection_smoke --n 12 --seeds 0 1 --families normal jordan gaussian --rhos 0.6 0.9 --alphas 0.5 1.0 --gains 0.7 1.0 1.3 --steps 350 --burn 100 --horizon 8 --resolvent-points 12`

Le test rapide vérifie le pipeline. Il ne suffit pas pour une conclusion scientifique.

## Sorties

- `dataset.csv` : descripteurs et cibles par matrice/gain.
- `model_comparison.csv` : MSE, MAE et R2 par famille testée et modèle.
- `predictions.csv` : prédictions individuelles.
- `phi_thresholds.csv` : seuil train-only, score externe et score au seuil fixe 0.773.
- `summary.json` : paramètres, protocole et limites.

## Interprétation

Un modèle ne gagne que si son amélioration est répétée sur plusieurs familles tenues à l'écart. Comparer les moyennes seules ne suffit pas. Examiner les scores par famille, les intervalles bootstrap groupés par matrix_id, les résidus, les dimensions et les gains.

Un R2 négatif est possible et signifie que le modèle est moins bon que la prédiction par la moyenne du jeu test. Ne pas supprimer ces résultats.

Le script ne réalise pas encore :
- bootstrap groupé par matrice ;
- nested CV pour choisir la régularisation ;
- validation leave-one-dimension-out ;
- analyse de puissance ;
- ajustement de BBP_obs.

Ces extensions doivent être ajoutées avant une revendication de robustesse quantitative.