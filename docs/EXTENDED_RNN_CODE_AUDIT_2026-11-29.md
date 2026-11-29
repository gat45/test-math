# Audit complet du script RNN fourni — 2026-11-29

## Verdict exécutif

Le script utilisateur ne peut pas, à lui seul, produire les résultats annoncés précédemment pour la loi BBP compacte, la frontière \(\Phi_c=0.773\), le score R²≈0.997 ou la classification à 99,2 %. Il ne calcule ni BBP_obs, ni \(\Phi\), ni H, ni r_eff, ni régression, ni classification, ni séparation train/test.

Son calcul de Lyapunov est incorrect. Son seuil spectral contient un facteur 0,6 absent de la dynamique. Les seuils issus de la variance et de la moyenne des deux seuils ne sont pas des estimateurs critiques justifiés.

Les nouvelles expériences synthétiques du dépôt corrigent le calcul tangent et ajoutent M0–M4, LOFO, LODO et bootstrap groupé par matrice. Elles vérifient le pipeline et permettent des tests de réfutation. Elles ne remplacent pas les données originales manquantes.

## 1. Relecture ligne par ligne

### 1.1 Génération de W

\[
W_{ij}\sim\mathcal N(0,1/N)
\]

C'est une matrice de Ginibre réelle avec une normalisation usuelle. Pour les grandes dimensions, le rayon spectral est typiquement proche de 1. Les matrices sont généralement non normales.

Limite : une seule famille de matrices est générée. Le code initial ne teste ni matrices normales, ni Jordan, ni matrices creuses, ni autres distributions.

### 1.2 Seuil spectral

Le code calcule :

\[
g_{spec}=\frac{1}{0.6\rho(W)}
\]

Mais la dynamique réelle est :

\[
x_{t+1}=\tanh(gWx_t).
\]

Au voisinage de zéro, le Jacobien vaut \(J(0)=gW\). Le seuil de stabilité locale de l'état nul est donc :

\[
\boxed{g_c^{lin}=1/\rho(W)}
\]

Le facteur 0,6 n'apparaît pas dans la dynamique. Il crée un biais systématique de facteur \(1/0.6\). Le seuil retourné n'est cohérent que si la dynamique contient réellement un facteur fixe 0,6, ce qui n'est pas le cas ici.

Cette formule décrit la stabilité linéaire locale de l'état nul. Elle ne constitue pas, à elle seule, une preuve du seuil de chaos DMFT.

### 1.3 Dynamique

\[
x_{t+1}=\tanh(gWx_t)
\]

L'implémentation correspond à cette équation. Toutefois, le programme ne retire pas de période de burn-in avant de calculer la variance. Les transitoires sont donc inclus.

### 1.4 Variance

Le code calcule la moyenne des variances temporelles par neurone. Cette quantité peut mesurer l'activité fluctuante après convergence, mais T=100 et l'absence de burn-in rendent la mesure sensible aux transitoires.

Le maximum de cette courbe sur 40 valeurs de g n'est pas une définition générale du seuil critique. Il peut être déplacé par la saturation de tanh, les oscillations, les transitoires et la grille de gains.

Il faut enregistrer séparément l'activité moyenne \(q=\langle x_i^2\rangle\), la variance temporelle, et les résultats après burn-in.

### 1.5 Lyapunov : erreur bloquante

Le code initial calcule la distance entre deux trajectoires, puis normalise l'état complet x2 :

\[
x_2\leftarrow x_2/\|x_2\|.
\]

Cette opération ne normalise pas la perturbation \(x_2-x_1\). Elle change la trajectoire de référence et détruit l'information de croissance infinitésimale.

De plus, la moyenne de \(\log\|x_1-x_2\|\) n'est pas l'exposant de Lyapunov. Il manque le rapport de croissance de la perturbation à chaque itération.

Pour cette carte, le Jacobien tangent est :

\[
J_t=\operatorname{diag}(1-x_{t+1}^2)\,gW.
\]

La méthode de Benettin propage un vecteur tangent :

\[
v_{t+1}=J_tv_t/\|J_tv_t\|,
\qquad
\lambda_1\simeq\frac1T\sum_t\log\|J_tv_t\|.
\]

Le nouveau script scripts/rnn_extended_audit.py applique cette méthode, avec burn-in, répétitions de graines et sauvegarde des observations. La convergence doit encore être contrôlée en augmentant T et le nombre de conditions initiales.

### 1.6 Sélection des seuils

Le code initial utilise :
- le maximum de variance ;
- le point de la grille où la valeur absolue de Lyapunov est minimale ;
- la moyenne arithmétique de ces deux valeurs.

Le point le plus proche de zéro sur une grille peut ne pas être un zéro interpolé. Il peut aussi être sélectionné sans changement de signe. La moyenne des deux seuils mélange deux phénomènes différents sans modèle statistique ou justification physique.

Décision : ne pas publier g_socs comme seuil critique. Publier séparément g_var, le zéro interpolé de \(\lambda_1(g)\) s'il existe, et \(g_c^{lin}\).

## 2. Réponses aux questions de provenance

| Question | Réponse | Preuve disponible |
|---|---|---|
| Ce code a-t-il produit R²≈0.997 ? | Non, pas ce code seul. | Aucun ajustement ni calcul de R². |
| A-t-il produit 99,2 % ? | Non, pas ce code seul. | Aucun label, classifieur ou score. |
| A-t-il produit \(\Phi_c=0.773\) ? | Non. | Aucune variable Phi ou recherche de seuil. |
| A-t-il produit A=2.099, gamma=0.650, beta=0.800 ? | Non. | Aucun observable BBP ni ajustement exponentiel. |
| Le seuil a-t-il été sélectionné sur train uniquement ? | Inconnu pour l'ancien résultat. | Le code initial n'a pas de train/test. |
| Les matrices d'un même générateur sont-elles séparées entre train et test ? | Non applicable au code initial. | Aucune partition. |
| Les résultats sont-ils reproductibles ? | Pas avec le code initial. | Pas de graines fixées, seulement 10 tirages. |
| Le seuil spectral est-il cohérent ? | Non. | Facteur 0,6 absent de la dynamique. |

Ces réponses n'excluent pas qu'un autre script non fourni ait produit ces valeurs. Elles établissent seulement que le script présent ne les calcule pas.

## 3. Nouvelles investigations intégrées

Le script scripts/rnn_extended_audit.py ajoute :

1. **Lyapunov tangent** : Jacobien exact de la carte, burn-in et répétitions.
2. **M0** : référence linéaire fondée sur \(g\rho(W)\) et \(g\|W\|_2\).
3. **M1–M4** : comparaison des descripteurs proposés, avec le gain g dans les modèles.
4. **LOFO** : une famille de générateurs entière est tenue à l'écart.
5. **LODO** : une dimension entière est tenue à l'écart.
6. **Bootstrap groupé** : rééchantillonnage par matrix_id, et non par ligne/gain. Les deltas de MSE sont appariés sur les mêmes observations.
7. **Frontière Phi** : seuil optimisé sur le train uniquement, puis évalué sur la famille ou dimension tenue à l'écart. Le seuil fixe 0,773 est rapporté séparément.
8. **Sorties auditables** : dataset, métriques par fold, prédictions, seuils Phi, intervalles bootstrap et résumé JSON.

M0 est un baseline de référence explicite, pas un modèle nul universel. Les comparaisons restent exploratoires.

## 4. Limites qui restent ouvertes

- Les données brutes qui auraient produit R²≈0.997 et 99,2 % ne sont pas dans le dépôt.
- Le manifeste des splits historiques est absent.
- La définition opérationnelle de BBP_obs, du bruit nul et du spike n'est pas fournie. BBP_obs reste donc non calculé.
- La frontière Phi n'est pas définie pour H=0, car Z=alpha_w rho H vaut zéro et log(Z) n'existe pas. Les matrices normales sont exclues du test Phi, mais restent dans les autres comparaisons si les caractéristiques sont finies.
- Les exposants proches de zéro dépendent de la durée, du burn-in, des conditions initiales et du seuil de label.
- LOFO et LODO mesurent le transfert sur les générateurs et dimensions inclus dans ce protocole. Ils ne démontrent pas l'universalité.
- Un gain prédictif ne prouve pas une causalité.

## 5. Exécution

Installation :

python -m pip install -r requirements.txt

Audit étendu :

python scripts/rnn_extended_audit.py --out results/extended_audit --n 24 40 --seeds 0 1 2 3 4 5 --steps 1200 --burn 300 --lyapunov-repeats 2

Le programme exporte :
- dataset.csv
- fold_metrics.csv
- predictions.csv
- phi_thresholds.csv
- grouped_bootstrap.csv
- summary.json

## 6. Critères de décision

- M0 est la référence. Un M1–M4 est intéressant seulement si son erreur OOS est inférieure à M0 sur plusieurs folds.
- Un delta MSE négatif favorise le modèle candidat. Son intervalle bootstrap doit être examiné.
- Un seuil Phi est transférable seulement si ses performances restent bonnes sur des familles et dimensions non utilisées pour le sélectionner.
- Les résultats proches de \(\lambda_1=0\) doivent être recalculés avec plus d'itérations et plusieurs conditions initiales.
- Aucune conclusion sur la loi BBP ne doit être publiée avant définition et calcul indépendant de BBP_obs.

## 7. Références

- Sompolinsky, Crisanti & Sommers (1988), chaos dans les réseaux récurrents : https://doi.org/10.1103/PhysRevLett.61.259
- Yildiz, Jaeger & Kiebel (2012), Echo State Property : https://doi.org/10.1016/j.neunet.2012.07.005
- Baik, Ben Arous & Péché (2005), phase transition of eigenvalues : https://doi.org/10.1214/009117905000000233
- Benaych-Georges & Nadakuditi (2011) : https://arxiv.org/abs/0910.2120
- Trefethen & Embree, Spectra and Pseudospectra : https://press.princeton.edu/books/hardcover/9780691119465/spectra-and-pseudospectra

---
**Statut :** code et protocole ajoutés ; conclusions empiriques historiques non reproduites faute de données et de manifeste.
