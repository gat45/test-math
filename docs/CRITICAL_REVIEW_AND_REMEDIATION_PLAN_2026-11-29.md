# Rapport critique et plan de remédiation — 2026-11-29

- Dépôt : https://github.com/gat45/test-math
- Statut : revue croisée, corrections P0 partielles intégrées, plan d'investigation.
- Règle : distinguer établi, implémenté, testé, observé, reproduit, validé hors échantillon, inconnu et réfuté dans le domaine testé.

## 1. Décisions immédiates

### 1.1 Convention de non-normalité

Définition retenue :
\[
H(W)=\frac{\|W^*W-WW^*\|_F}{\|W\|_F^2},\quad W\ne0,
\qquad H(0)=0\ \text{par convention}.
\]
Pour les matrices réelles, \(W^*=W^T\). Pour les matrices complexes, l'adjoint conjugué est obligatoire.

État du code :
- \`rnn_hypothesis_tests.py\` : H(0)=0 et adjoint conjugué intégrés.
- \`criticality_hypotheses.py\` : H(0)=0 et adjoint conjugué déjà présents.
- \`spectral_framework.py\` : conversion réelle silencieuse retirée ; H(0)=0 et adjoint conjugué utilisés.
- Tests complexes ajoutés dans \`tests/test_spectral_framework.py\`.

### 1.2 Convention de résolvante

Convention commune :
\[
R_\delta(W)=\max_{\theta\in\{2\pi j/m\}}
\left\|\left((1+\delta)\rho(W)e^{i\theta}I-W\right)^{-1}\right\|_2,
\quad \delta=0.05.
\]
C'est un maximum de norme 2 sur un contour circulaire discrétisé. Ce n'est ni une intégrale, ni une constante de Kreiss, ni une frontière exacte de pseudospectre. Le nombre de points doit être conservé dans les métadonnées. Pour \\(\\rho(W)=0\\), le contour par défaut a un rayon nul et passe par le spectre : la résolvante est singulière et le code retourne \\(+\\infty\\).

Cette convention remplace le cercle unité fixe, le contour 1.05 rho et la moyenne du logarithme. Les champs historiques \`log_resolvent_mean\` sont remplacés dans la campagne critique par \`resolvent_peak_grid\`. Ne pas comparer directement des fichiers produits par les anciennes conventions.

### 1.3 Pseudo-réplication

Dans \`rnn_model_selection.py\`, \`matrix_id\` ne contient plus \`alpha_w\). La trajectoire et le Lyapunov sont calculés une seule fois par matrice et gain, puis réutilisés pour les différentes valeurs de \`alpha_w\`. Les observations restent identifiées séparément par alpha et gain. C'est l'unité d'échantillonnage correcte lorsque alpha ne modifie pas W.

### 1.4 Nested cross-validation

La sélection ridge est intégrée dans une boucle interne LOFO sur les familles d'entraînement uniquement. Le fold externe conserve une famille entière hors entraînement. Les poids d'entraînement et de validation équilibrent les matrices (matrix_id) afin que les variantes gain/alpha ne dominent pas le score. Les seuils de classification restent sélectionnés dans les seules données d'entraînement. Cette nested CV LOFO reste limitée aux familles synthétiques fournies ; une validation externe sur des générateurs ou données réelles indépendants reste nécessaire.

## 2. Zone marginale et déséquilibre de classes

La classification binaire de \(\lambda_1\) est inadéquate près de zéro. Introduire trois états :
- stable / négatif si \(\lambda_1<-\epsilon\) ;
- indéterminé si \(|\lambda_1|\le\epsilon\) ;
- positif si \(\lambda_1>\epsilon\).

Rapporter epsilon, durée, burn-in, graines et incertitude. Ne pas supprimer la zone indéterminée silencieusement.

Quand la classe positive est rare, ne pas utiliser l'accuracy brute comme métrique de performance. Rapporter balanced accuracy, sensibilité, spécificité, PR-AUC, prévalence et matrice de confusion. Une baseline majoritaire doit être affichée, mais ne doit pas être présentée comme une bonne détection.

## 3. Saturation tangentielle

Pour la carte autonome :
\[
x_{t+1}=\tanh(gWx_t),\qquad
J_t=D_tgW,\quad D_t=\operatorname{diag}(1-x_{t+1,i}^2).
\]
La moyenne de \(1-x^2\) n'est qu'un résumé scalaire. En général :
\[
\rho(D_tgW)\ne g\rho(W)\langle 1-x^2\rangle.
\]
La matrice diagonale \(D_t\) ne commute pas nécessairement avec W. Le gain tangent effectif ne doit donc pas être présenté comme un seuil exact. Mesurer la distribution des entrées diagonales, les valeurs singulières de \(J_t\), les produits temporels et les exposants QR.

## 4. Audit de littérature : distinctions nécessaires

### 4.1 DMFT — SCS 1988

Sompolinsky, Crisanti et Sommers étudient un réseau neuronal en temps continu avec couplages aléatoires asymétriques et une théorie de champ moyen dynamique exacte dans la limite de grande dimension. Leur article rapporte une transition stationnaire-chaotique et le calcul du plus grand exposant de Lyapunov.

Le projet utilise aussi une carte discrète autonome \(x_{t+1}=\tanh(gWx_t)\). Les seuils de la théorie SCS ne sont pas transférables automatiquement à cette carte. Une analyse DMFT discrète nécessiterait de dériver la dynamique d'autocorrélation et les hypothèses d'ensemble adaptées.

Source : [SCS 1988, Physical Review Letters](https://doi.org/10.1103/PhysRevLett.61.259).

### 4.2 BBP — ne pas mélanger Wigner, covariance et Ginibre

La formule
\[
\lambda_{\rm out}=\theta+\theta^{-1}
\]
et le seuil \(\theta=1\) correspondent au modèle Wigner spiké normalisé (par exemple GOE avec bord du bulk à 2), sous les conventions usuelles. La transition BBP originale concerne les valeurs propres extrêmes de matrices de covariance complexes spikées. Ce ne sont pas des formules universelles pour toute matrice bruitée.

Pour \(Y=X+\theta uu^T\) avec X Ginibre non hermitienne :
- le spectre est généralement complexe ; \(\lambda_{\max}\) n'est pas une statistique définie sans ordre supplémentaire ;
- il faut étudier le module de l'outlier et un bord radial du bulk ;
- la loi \(\theta+1/\theta\) ne doit pas être utilisée comme oracle sans théorème correspondant au modèle exact.

Une expérience Wigner-spike et une expérience Ginibre doivent donc être deux campagnes distinctes. Dans le cas Ginibre complexe, préciser \(uu^*\), la distribution et l'échelle de X, la normalisation, la statistique radiale, l'overlap gauche/droite et la loi limite.

Sources :
- [Baik, Ben Arous & Péché 2005, Annals of Probability](https://doi.org/10.1214/009117905000000233) — modèle de covariance.
- [Knowles & Yin, The Isotropic Semicircle Law and Deformation of Wigner Matrices](https://doi.org/10.1002/cpa.21450) — modèle Wigner déformé.
- [Dubach, Fares & Thomas 2026, arXiv:2606.16609](https://arxiv.org/abs/2606.16609) — stabilité des outliers pour la loi circulaire ; vérifier les hypothèses exactes avant de transposer une formule.

Aucun \`BBP_obs\` n'est défini tant que l'outlier, le bulk, la règle de détection et le modèle nul ne sont pas spécifiés.

### 4.3 Non-normalité et transitoire

Le pseudospectre est défini par :
\[
\Lambda_\varepsilon(A)=\{z:\|(zI-A)^{-1}\|_2\ge\varepsilon^{-1}\}.
\]
La constante de Kreiss est liée à des bornes de croissance transitoire, mais la résolvante sur un cercle choisi n'est pas la constante de Kreiss. Henrici H est un indicateur de non-normalité, pas un prédicteur complet de \(G_{\max}\). Le contre-exemple interne de deux matrices à H égal et gains très différents interdit de traiter H comme statistique suffisante.

Référence : Trefethen & Embree, *Spectra and Pseudospectra*, Princeton University Press, https://press.princeton.edu/books/hardcover/9780691119465/spectra-and-pseudospectra.

### 4.4 Echo State Networks

Le rayon spectral est un réglage fréquent, mais \(\rho(W)<1\) n'est ni une condition nécessaire générale, ni une condition suffisante générale de l'ESP dans les configurations usuelles avec entrée et non-linéarités. Il faut tester la tâche et les propriétés de contraction/oubli pour le protocole précis.

Sources :
- [Yildiz, Jaeger & Kiebel 2012, Re-visiting the echo state property](https://doi.org/10.1016/j.neunet.2012.07.005).
- [Viehweg, Worthmann & Mäder 2023, Parameterizing ESNs for multi-step time series prediction](https://doi.org/10.1016/j.neucom.2022.10.087).

## 5. État des expériences

| Expérience | État dans le dépôt | Limite restante |
|---|---|---|
| ESN NARMA-10 | Implémentée ; smoke CI exécuté | Nested CV, campagnes longues, Mackey–Glass |
| Spectre QR complet | Implémenté dans le benchmark ESN | Distinguer spectre conditionnel et autonome ; convergence en N et T |
| Intervention cisaillement | Campagne contrôlée existante | Ajouter diagnostics causaux et analyses multi-graines |
| BBP | Non implémenté comme campagne dédiée | Définir modèles Wigner et Ginibre séparément |
| Bassins / attracteurs | Non implémenté | Points fixes, cycles, attracteurs et bassins |
| Distance à la normalité / conditionnement des vecteurs propres | Partiel / absent | Mesures robustes aux matrices défectives et presque défectives |
| Nested CV ridge LOFO | Implémentée dans rnn_model_selection.py | Validation externe indépendante encore nécessaire |
| Zone marginale | À intégrer | Label à trois états et analyse de sensibilité à epsilon |

## 6. Plan d'action par priorité

### P0 — fondations
1. Finaliser les tests complexes sur tous les modules.
2. Ajouter un test de cohérence numérique de la résolvante dans les trois modules.
3. Vérifier les fichiers historiques générés : ne pas fusionner des valeurs obtenues avec des conventions différentes.
4. Ajouter le modèle Wigner-spike comme test BBP de référence ; ne pas le confondre avec Ginibre.
5. Conserver les anciens résultats comme archives, pas comme sorties comparables.

### P1 — validation externe
1. Étendre la nested CV groupée par matrice au benchmark ESN et valider sur des familles externes indépendantes.
2. NARMA-10 : plusieurs dimensions, familles, rayons, graines et répétitions.
3. Mackey–Glass et tâches de mémoire.
4. Spectre QR complet autonome et conditionnel.
5. Interventions de cisaillement avec spectre apparié.
6. Analyse de résidus par famille, dimension et rayon.

### P2 — raffinement
1. Zone marginale de Lyapunov.
2. Distance à la normalité et conditionnement des vecteurs propres.
3. Bassins et dimension d'attracteur.
4. Comparaison avec des matrices provenant de tâches ou systèmes réels.
5. Sensibilité aux seeds, burn-in, horizon, epsilon et maillage.

### P3 — publication
1. Publier les résultats négatifs et les échecs de transfert.
2. Joindre les manifests, versions, graines et artefacts.
3. Distinguer les heuristiques utiles d'une loi universelle.
4. Ne publier aucun chiffre historique non reproduit comme résultat acquis.

## 7. Synthèse probatoire

### Établi mathématiquement
- Le jacobien à l'origine de la carte est \(gW\).
- Pour \(\rho(W)>0\) et \(g\ge0\), la stabilité locale asymptotique de l'origine change à \(g=1/\rho(W)\), hors cas de bord nécessitant une analyse non linéaire.
- La non-normalité peut produire une amplification transitoire malgré un rayon spectral inférieur à un.
- Stabilité locale, contraction globale, exposants de Lyapunov et chaos ne sont pas des notions interchangeables.

### Réfuté dans le domaine synthétique communiqué
- Les coefficients historiques de Ψ et le seuil Φ=0.773 n'ont pas montré de pouvoir prédictif hors échantillon dans les campagnes rapportées.
- La précision de 99,2 % est expliquée par le déséquilibre de classes et la baseline majoritaire ; elle ne valide pas Φ.
- Les revendications de faible amplification et de facteur cinq ne sont pas soutenues par les observations rapportées.

Ces conclusions sont rapportées à partir des résultats communiqués dans le projet ; elles ne sont pas des exécutions indépendantes de ce rapport.

### Inconnu
- Une version modifiée de Ψ peut-elle être utile dans un sous-régime ?
- Un observable BBP bien défini peut-il être prédit par des descripteurs de W ?
- Les résultats se transfèrent-ils à des matrices réelles et des tâches réelles ?
- H, le conditionnement des vecteurs propres ou la distance à la normalité est-il le meilleur descripteur ?
- Existe-t-il une loi universelle ? Aucune preuve actuelle ne l'établit.

## 8. Sources complètes

- [SCS, 1988] H. Sompolinsky, A. Crisanti, H. J. Sommers. "Chaos in Random Neural Networks." Physical Review Letters 61, 259–262. https://doi.org/10.1103/PhysRevLett.61.259
- [BBP, 2005] J. Baik, G. Ben Arous, S. Péché. "Phase transition of the largest eigenvalue for nonnull complex sample covariance matrices." Annals of Probability 33(5), 1643–1697. https://doi.org/10.1214/009117905000000233
- [Knowles & Yin] A. Knowles, J. Yin. "The Isotropic Semicircle Law and Deformation of Wigner Matrices." Communications on Pure and Applied Mathematics. https://doi.org/10.1002/cpa.21450
- [Dubach et al., 2026] C. Dubach, M. Fares, C. Thomas. "On stability of outliers from the circular law." arXiv. https://arxiv.org/abs/2606.16609
- [Trefethen & Embree, 2005] L. N. Trefethen, M. Embree. "Spectra and Pseudospectra: The Behavior of Nonnormal Matrices and Operators." Princeton University Press. https://press.princeton.edu/books/hardcover/9780691119465/spectra-and-pseudospectra
- [Yildiz et al., 2012] I. B. Yildiz, H. Jaeger, S. J. Kiebel. "Re-visiting the echo state property." Neural Networks 35, 1–9. https://doi.org/10.1016/j.neunet.2012.07.005
- [Viehweg et al., 2023] J. Viehweg, K. Worthmann, P. Mäder. "Parameterizing echo state networks for multi-step time series prediction." Neurocomputing 522, 214–228. https://doi.org/10.1016/j.neucom.2022.10.087


## 9. Corrections d'implémentation et nouvelles campagnes

### 9.1 Résolvante : contrat corrigé

resolvent_peak() retourne maintenant la norme 2 maximale sur la grille circulaire, et non son logarithme. resolvent_log_peak() expose explicitement le logarithme. resolvent_mean_log() conserve la moyenne des logarithmes. Les valeurs des anciennes campagnes doivent être recalculées si elles utilisaient le retour historique mal nommé.

Pour W=diag(0.8,0.2), avec 64 points et marge 0.05, le test analytique attend R_peak=25 et log(R_peak)=log(25).

### 9.2 Jacobiennes et couplage multi-modes

rnn_jacobian_trace.py génère les Jacobiennes exactes de la carte tanh et écrit un manifeste avec paramètres et hash de W. ordered_jacobian_diagnostics.py calcule les produits ordonnés h_L et, pour les paires adjacentes, C_t=V_(t+1)^* U_t. Il compare le gain exact de J_(t+1)J_t aux approximations tronquées à k modes.

Le score à un mode n'est pas assimilé à la réinjection complète. Les tests vérifient la factorisation exacte lorsque k=N.

### 9.3 Observable BBP opérationnel — modèle Wigner seulement

bbp_wigner_diagnostics.py définit l'observable comme un vecteur : lambda_max(Y), lambda_max(Y)-2 (écart au bord asymptotique du bulk), et |u* v_max|^2 (recouvrement avec le vecteur spike). Le modèle est Y=G+theta*u*u.T, G GOE avec variance hors diagonale 1/N. Pour theta>1, les valeurs théoriques de référence sont theta+1/theta et 1-1/theta^2. Pour theta<=1, il n'y a pas d'outlier séparé asymptotique. Ces formules ne s'appliquent pas au modèle Ginibre non hermitien ; celui-ci reste une campagne séparée non définie.

### 9.4 Limites

Les nouvelles campagnes CI sont des smoke tests. Elles vérifient le calcul, les formes, la reproductibilité et les artefacts. Elles ne démontrent ni une loi universelle, ni la validité de Psi/Phi, ni une nouveauté scientifique.
