# Revue croisée, corrections et plan d'investigation — 2026-11-29

- Dépôt : https://github.com/gat45/test-math
- Branche cible : main
- Révision auditée : abe094cc9b370d66d12c27673ebb01985205d6a7
- Périmètre : scripts RNN, estimation de Lyapunov, M0–M4, LOFO/LODO, bootstrap, documentation et CI.
- Nature : audit de code et protocole de réfutation sur matrices synthétiques. Aucun résultat empirique utilisateur n'est reproduit ici.

## 1. Résumé exécutif

Le dépôt a une base exploitable. Il sépare correctement la stabilité locale, l'amplification transitoire et la stabilité tangentielle le long d'une trajectoire. Il ne démontre pas encore la loi BBP proposée, la frontière Phi, ni les scores historiques.

Corrections confirmées :
1. Le seuil linéaire de la carte (x_{t+1}=\tanh(gWx_t)) est (g_c=1/\rho(W)), si \(\rho(W)>0\). Le facteur 0,6 du script initial n'est pas dans la dynamique.
2. L'estimation de Lyapunov doit propager un vecteur tangent avec (J_t=\operatorname{diag}(1-x_{t+1}^2)gW). La normalisation de l'état (x_2) ne normalise pas une perturbation.
3. Le maximum de variance n'est pas, à lui seul, un seuil de transition.
4. La moyenne de deux seuils hétérogènes ne définit pas un seuil critique.
5. Les valeurs (R^2\approx0.997), 99,2 %, (\Phi_c\approx0.773), (A=2.099), (\gamma=0.650), (\beta=0.800) restent non reproduites sans données sources, définitions et manifeste de séparation.

Correction de code appliquée dans cette révision :
- Le gain transitoire (G_{max}) inclut désormais (k=0), donc la matrice identité et un gain égal à 1. Sans ce cas, une matrice contractante pouvait produire un « gain maximal » inférieur à 1 alors que le maximum sur (0\leq k\leq K) vaut au moins 1.

## 2. Contrôle du code

### 2.1 Lyapunov tangent

Le calcul tangent utilisé dans le banc étendu est cohérent avec la dérivée de la carte :
[
x_{t+1}=\tanh(gWx_t),\qquad
J_t=\operatorname{diag}(1-x_{t+1}^2)gW.
]
Le vecteur tangent est renormalisé à chaque pas et les logarithmes de norme sont accumulés après burn-in.

Limites à conserver :
- vérifier la convergence en augmentant les pas et le burn-in ;
- répéter avec plusieurs états initiaux, pas seulement plusieurs vecteurs tangents ;
- publier les distributions des exposants près de zéro ;
- vérifier séparément les trajectoires vers un point fixe, un cycle et un régime chaotique.

### 2.2 Gain transitoire

Définition utilisée après correction :
[
G_{max}(K)=\max_{0\leq k\leq K}\|W^k\|_2.
]
Le terme (k=0) impose (G_{max}\geq1). Le rapport doit préciser (K), la norme et la matrice exacte.

### 2.3 Résolvante

Le scanner échantillonne un cercle de rayon fixé. Il fournit un maximum sur une grille, pas la constante de Kreiss exacte, ni un pseudospectre complet. Le rapport doit conserver le nom « pic de résolvante sur grille » et publier le rayon, le nombre de points et la convention de norme.

### 2.4 Validation M0–M4

Le script étendu compare M0 à M1–M4. Il réalise des séparations LOFO et LODO et un bootstrap groupé par identifiant de matrice.

Points d'interprétation :
- les lignes partageant une même matrice ne sont pas des observations indépendantes ;
- le bootstrap par matrice réduit ce risque pour les intervalles, mais ne remplace pas une validation externe sur de nouveaux générateurs ;
- les familles normales ont (H=0), donc (Z=0) et (\log Z) est indéfini. Elles doivent rester dans les comparaisons applicables, mais ne peuvent pas être classées par Phi sans une définition alternative pré-enregistrée ;
- le seuil Phi appris sur train doit être rapporté séparément du seuil historique fixe 0,773 ;
- M0 est un comparateur minimal, pas un « modèle nul » universel.

### 2.5 Estimation de \(\alpha_w\)

Le dépôt doit distinguer les estimateurs :
- pente log-log sur valeurs singulières classées ;
- estimateur de Hill sur une queue de valeurs propres ou de valeurs singulières au carré ;
- méthode et seuil de queue avec test de stabilité.

Ces estimateurs ne sont pas interchangeables. Une comparaison valide doit utiliser les mêmes tenseurs, matrices, checkpoints et règles de sélection de queue. Ne pas mélanger \(W\), les valeurs singulières de \(W\), et les valeurs propres de (W^TW) sans le préciser.

## 3. Croisement théorique et sources

Les références à conserver dans le dossier, avec portée limitée :

- Sompolinsky, Crisanti & Sommers (1988), chaos et DMFT dans un réseau récurrent continu : https://doi.org/10.1103/PhysRevLett.61.259
- Yildiz, Jaeger & Kiebel (2012), Echo State Property et limites du critère de rayon spectral : https://doi.org/10.1016/j.neunet.2012.07.005
- Baik, Ben Arous & Péché (2005), transition spectrale BBP dans un modèle de matrices aléatoires perturbées : https://doi.org/10.1214/009117905000000233
- Benaych-Georges & Nadakuditi (2011), outliers et perturbations de faible rang : https://arxiv.org/abs/0910.2120
- Trefethen & Embree, outils de spectres et pseudospectres : https://press.princeton.edu/books/hardcover/9780691119465/spectra-and-pseudospectra

Ces références justifient les outils et distinctions mathématiques. Elles ne valident pas la formule composite (Z), la loi empirique (BBP_{obs}), ni la frontière Phi du projet.

## 4. Investigations prioritaires

### P0 — Tests logiciels
- Vérifier (G_{max}=1) pour une matrice contractante sur un horizon positif.
- Vérifier le Lyapunov tangent sur une matrice diagonale stable, où la valeur attendue est connue.
- Vérifier que les matrices normales produisent Phi non défini sans faire échouer le reste du pipeline.
- Vérifier que LOFO/LODO ne répartissent jamais une même matrice entre train et test.
- Vérifier que le bootstrap rééchantillonne des groupes matrix_id complets.

### P1 — Robustesse dynamique
- Balayer les pas (350, 1 200, 5 000), burn-in et conditions initiales.
- Mesurer la proportion de trajectoires convergeant vers zéro, un point fixe non nul, un cycle ou un régime irrégulier.
- Interpoler les changements de signe de \(\lambda_1(g)\) seulement si les deux côtés sont mesurés et convergents.
- Comparer le seuil local (1/\rho(W)), le seuil contractant (1/\|W\|_2), et le zéro de Lyapunov. Ne pas les fusionner.

### P2 — Falsification de Phi et Z
- Comparer M0–M4 sur LOFO et LODO.
- Ajouter des matrices appariées ayant le même rayon spectral et des niveaux de non-normalité différents.
- Tester des matrices normales, Jordan, gaussiennes, creuses et faible rang + bruit.
- Pré-enregistrer les définitions de (r_{eff}), \(\alpha_w\), les labels et le seuil Phi.
- Tester si le gain prédictif subsiste sur des familles non vues et sous bootstrap par matrice.

### P3 — Reproduction des résultats historiques
Exiger les données brutes, les identifiants de matrice, les seeds, le code d'ajustement, les splits, les définitions de (BBP_{obs}), (r_{eff}), (\alpha_w), (H), Phi et les versions logicielles. Sans ces éléments, les résultats historiques restent non vérifiés, sans être déclarés faux.

## 5. Exécution et vérification

Commandes recommandées :

```bash
python -m pip install -r requirements.txt
python -m py_compile scripts/rnn_hypothesis_tests.py scripts/rnn_model_selection.py scripts/rnn_extended_audit.py
python -m unittest discover -s tests -v
python scripts/rnn_extended_audit.py --out results/extended_audit --n 24 40 --seeds 0 1 2 3 4 5 --steps 1200 --burn 300 --lyapunov-repeats 2
```

Le test CI est un smoke test synthétique. Un PASS démontre que le pipeline s'exécute sur les cas choisis. Il ne démontre pas la validité scientifique des relations étudiées.

## 6. État de preuve

| Élément | Statut |
|---|---|
| Jacobien local (gW) | ÉTABLI |
| Seuil local (1/\rho(W)) | ÉTABLI sous \(\rho(W)>0\) |
| Jacobien tangent de la carte | ÉTABLI |
| Estimateur Benettin implémenté | CODE PRÉSENT ; convergence à tester |
| Gain transitoire incluant (k=0) | CORRIGÉ |
| M0–M4 / LOFO / LODO | CODE PRÉSENT ; résultats synthétiques à interpréter |
| Bootstrap groupé par matrice | CODE PRÉSENT ; couverture à étudier |
| Loi (BBP_{obs}) | NON VÉRIFIÉE |
| Frontière Phi et seuil 0,773 | NON VÉRIFIÉS |
| R²≈0,997 et précision 99,2 % | NON REPRODUITS |
| Causalité de H ou Z | NON ÉTABLIE |

## 7. Règle de publication

Ne publier aucun chiffre synthétique comme résultat empirique utilisateur. Chaque rapport de run doit contenir le commit, les paramètres complets, le nombre de matrices indépendantes, le nombre de répétitions, les seeds, les sorties brutes et les intervalles d'incertitude. Toute comparaison doit conserver les résultats négatifs.

---
Statut : audit et correction de définition intégrés. Les expériences de robustesse et la reproduction historique restent à exécuter avec leurs données et ressources.
