# Rapport de recherche et protocole de réfutation
## RNN discrètes, DMFT, non-normalité, rang effectif, observable BBP et frontière Φ

- Date : 2026-11-29
- Dépôt : https://github.com/gat45/test-math
- Branche : main
- Statut : cadrage scientifique + banc synthétique de réfutation
- Audit : séquentiel, une seule équipe d'analyse
- Langue : français

## Sommaire

1. [Résumé exécutif](#1-résumé-exécutif)
2. [Périmètre et revendications](#2-périmètre-et-revendications)
3. [Socle mathématique](#3-socle-mathématique)
4. [Croisement avec la littérature](#4-croisement-avec-la-littérature)
5. [Audit des relations proposées](#5-audit-des-relations-proposées)
6. [Hypothèses réfutables](#6-hypothèses-réfutables)
7. [Application proposée](#7-application-proposée)
8. [Protocole expérimental](#8-protocole-expérimental)
9. [Scripts et exécution](#9-scripts-et-exécution)
10. [Critères de décision](#10-critères-de-décision)
11. [Littérature et sources](#11-littérature-et-sources)
12. [Limites et données à fournir](#12-limites-et-données-à-fournir)

---

## 1. Résumé exécutif

Le travail contient un noyau mathématique exploitable et plusieurs hypothèses empiriques intéressantes. Il ne démontre pas encore une nouvelle loi universelle, une transition BBP nouvelle, ni une frontière de phase physique.

Le noyau solide est la distinction entre :
- stabilité linéaire locale de l'état nul ;
- amplification transitoire d'une matrice non normale ;
- stabilité le long d'une trajectoire non linéaire ;
- chaos asymptotique, caractérisé notamment par un exposant de Lyapunov maximal positif.

Ces notions ne sont pas équivalentes. La littérature sur les réseaux récurrents et les Echo State Networks confirme que le rayon spectral seul ne suffit pas à caractériser toutes les propriétés dynamiques ou l'Echo State Property (ESP). [Yildiz, Jaeger & Kiebel, Neural Networks, 2012](https://doi.org/10.1016/j.neunet.2012.07.005).

### Verdict

- **Exploitable maintenant** : calcul de \(\rho(W)\), mesure de non-normalité, valeurs singulières, rang de participation, gains transitoires, résolvante et exposants de Lyapunov.
- **À tester** : \(Z=\alpha_w\rho H\), la loi \(BBP_{obs}\), la frontière \(\Phi\), le seuil \(\Phi_c\), la redondance des variables et leur transfert entre générateurs.
- **Non démontré** : universalité des coefficients, interprétation BBP classique, existence de deux phases physiques, causalité de \(H\) ou de \(r_{eff}\).
- **Application recommandée** : sélectionner des Echo State Networks / réservoirs récurrents qui maximisent la mémoire utile et la prédiction, tout en contrôlant l'amplification et la fragilité dynamique.

Les valeurs \(R^2\simeq0.997\), classification 99,2 %, \(A=2.099\), \(\gamma=0.650\), \(\beta=0.800\), \(\Phi_c\simeq0.773\), stabilité walk-forward annoncée et autres chiffres sont traités comme **revendications utilisateur non reproduites**. Aucune donnée brute, graine, code d'ajustement, manifeste de séparation ou définition complète de l'observable n'est disponible dans le dépôt initial.

## 2. Périmètre et revendications

### 2.1 Modèle dynamique

Le modèle communiqué est :

\[
x_{t+1}=\tanh(gWx_t)
\]

La fonction tanh est appliquée composante par composante. \(W\in\mathbb R^{N\times N}\), \(g\) est le gain global et \(x_t\) l'état.

Il s'agit d'une carte discrète autonome. Elle ne doit pas être confondue avec le modèle continu de Sompolinsky, Crisanti et Sommers (SCS) :

\[
\dot x_i=-x_i+\sum_j J_{ij}\tanh(x_j)
\]

SCS établit une transition stationnaire-chaotique dans un cadre de couplages aléatoires asymétriques et de limite de grande dimension. Les hypothèses et l'équation diffèrent de la carte discrète étudiée ici. [SCS, Physical Review Letters, 1988](https://doi.org/10.1103/PhysRevLett.61.259).

### 2.2 Relations empiriques annoncées

\[
H(W)=\frac{\|W^TW-WW^T\|_F}{\|W\|_F^2}
\]

\[
Z=\alpha_w\rho(W)H(W)
\]

\[
BBP_{obs}=A Z^\gamma\exp(-\beta/r_{eff})+\eta
\]

Paramètres annoncés :
\[
A=2.099,\quad \gamma=0.650,\quad \beta=0.800
\]

Frontière annoncée :
\[
\Phi=\log Z-\lambda\log r_{eff},\qquad \Phi_c\simeq0.773
\]

Valeurs annoncées :
\[
\lambda\simeq-0.07,\quad \gamma\simeq0.65
\]

Le fait que \(\lambda\ne\gamma\) signifie que la frontière n'est pas une simple réécriture de la loi BBP. Il ne prouve pas deux mécanismes physiques distincts.

### 2.3 Autres revendications

- \(R^2\simeq0.997\) pour la loi compacte.
- Classification annoncée à 99,2 %.
- Walk-forward avec écart-type annoncé proche de 0,0012.
- \(r_{eff}\) annoncé comme variable dominante.
- \(H,\alpha_w,\rho\) annoncés comme individuellement redondants.
- \(G_{max}\) annoncé non significatif.
- \(\Delta MSE\simeq0\) pour le couplage.
- \(\Phi_{coupling}=\rho\alpha_w(1+H)=Z+\alpha_w\rho\).

Ces nombres ne sont pas vérifiables sans artefacts expérimentaux. La dernière identité est algébrique et ne constitue pas une preuve indépendante.

## 3. Socle mathématique

### 3.1 Stabilité locale de l'état nul

À \(x=0\), \(\tanh(u)=u+O(\|u\|^3)\). Ainsi :

\[
x_{t+1}=gWx_t+O(\|x_t\|^3)
\]

Le jacobien à l'origine est \(J(0)=gW\). L'état nul est localement asymptotiquement stable si :

\[
\rho(gW)=|g|\rho(W)<1
\]

Pour \(\rho(W)>0\) et \(g\geq0\) :

\[
g_{local}=\frac{1}{\rho(W)}
\]

**Important :** ce résultat est un critère de stabilité locale de l'état nul. Ce n'est pas, sans hypothèses supplémentaires, un seuil universel DMFT ou le seuil de chaos de la carte non linéaire.

### 3.2 Jacobien le long d'une trajectoire

Le jacobien dépend de l'état :

\[
J_t=gD_tW,\qquad
D_t=\operatorname{diag}(1-x_{t+1,i}^2)
\]

La propagation d'une petite perturbation sur \(k\) pas dépend du produit ordonné :

\[
P_{t,k}=J_{t+k-1}\cdots J_{t+1}J_t
\]

Le plus grand exposant de Lyapunov est :

\[
\lambda_1=\limsup_{k\to\infty}
\frac{1}{k}\log\|P_{t,k}\|_2
\]

Il faut distinguer :
- \(\rho(gW)\), propriété du jacobien à l'origine ;
- \(\|W^k\|_2\), amplification linéaire transitoire ;
- \(\lambda_1\), croissance asymptotique le long de la trajectoire non linéaire.

### 3.3 Non-normalité

Une matrice est normale si \(W^TW=WW^T\) pour une matrice réelle. Le commutateur utilisé est une mesure admissible de non-normalité :

\[
H(W)=\frac{\|W^TW-WW^T\|_F}{\|W\|_F^2}
\]

Conditions :
- \(H(W)\) est indéfini pour \(W=0\) ;
- pour une matrice complexe, utiliser l'adjoint \(W^*\) ;
- \(H\) n'est pas une mesure universelle de gain transitoire ;
- deux matrices ayant le même \(H\) peuvent avoir des résolvantes et gains transitoires différents.

Mesures complémentaires recommandées :

\[
G_K(W)=\max_{1\leq k\leq K}\|W^k\|_2
\]

\[
R_\Gamma(W)=\max_{z\in\Gamma}\|(zI-W)^{-1}\|_2
\]

Le contour \(\Gamma\), sa discrétisation et la normalisation doivent être indiqués. Une intégrale de résolvante sans contour et mesure définis n'est pas reproductible.

### 3.4 Rang effectif

Définir explicitement les valeurs singulières \(\sigma_i\). Deux options à comparer :

Rang de participation :
\[
r_{PR}=\frac{(\sum_i\sigma_i^2)^2}{\sum_i\sigma_i^4}
\]

Rang entropique :
\[
p_i=\frac{\sigma_i}{\sum_j\sigma_j},\qquad
r_{ent}=\exp(-\sum_i p_i\log p_i)
\]

Ces deux définitions ne sont pas interchangeables. Le rang de participation des valeurs singulières est le choix primaire proposé pour le banc de tests. Il faut publier les deux et tester la robustesse des coefficients.

### 3.5 Saturation

Pour la tanh, le gain local neuronal vaut :

\[
s_{t,i}=1-\tanh^2((gWx_t)_i)
\]

Une saturation forte réduit le gain local. Le modèle expérimental doit enregistrer la moyenne et la distribution de \(s_{t,i}\). Un même \(W\) peut avoir des dynamiques différentes selon les entrées, biais et états initiaux.

## 4. Croisement avec la littérature

### 4.1 DMFT et chaos des réseaux aléatoires

Sompolinsky, Crisanti et Sommers (1988) étudient un modèle continu avec couplages aléatoires asymétriques. Leur DMFT est exacte dans la limite \(N\to\infty\), sous les hypothèses du modèle, et caractérise la transition par les autocorrélations et le plus grand exposant de Lyapunov.

Source : https://doi.org/10.1103/PhysRevLett.61.259

Conséquence : le mot DMFT ne doit pas être utilisé comme simple synonyme de \(1/\rho(W)\). Pour revendiquer une prédiction DMFT, préciser l'ensemble statistique de \(W\), le scaling en \(N\), les corrélations, l'ordre des limites et l'équation étudiée.

### 4.2 Echo State Property et rayon spectral

Yildiz, Jaeger et Kiebel (2012) montrent que le critère couramment utilisé \(\rho(W)<1\) n'est pas suffisant pour garantir l'ESP dans tous les cas. Ils donnent des conditions suffisantes plus fortes pour les ESN standards et les réseaux à fuite.

Source : https://doi.org/10.1016/j.neunet.2012.07.005

Une condition contractante simple pour tanh est \(\|W\|_2<1\), car tanh est 1-Lipschitz. Cette condition est suffisante mais conservatrice. Le rayon spectral est une information nécessaire dans certains cadres et utile en pratique, mais ne décrit pas à lui seul toute la dynamique.

### 4.3 Non-normalité et amplification

La non-normalité permet une amplification transitoire même lorsque toutes les valeurs propres sont à l'intérieur du disque unité. La littérature sur les pseudospectres et les matrices non normales fournit les outils adaptés : norme des puissances, résolvante, constante de Kreiss et pseudospectre.

Le dépôt doit traiter ces grandeurs comme mesures complémentaires, pas comme synonymes de \(H\).

### 4.4 RNN non normales et chaos

La prépublication *Non-Normal Route to Chaos* (Sornette, Saiprasad & Troude, 2026) construit des cartes déterministes non normales où le rayon spectral instantané reste inférieur à 1, mais où l'amplification transitoire et la réinjection peuvent conduire à un exposant de Lyapunov positif.

Source : https://arxiv.org/abs/2603.08191

Cette étude rend plausible l'investigation d'un écart entre stabilité spectrale et chaos. Elle ne prouve pas que la carte \(x_{t+1}=\tanh(gWx_t)\) présente le même mécanisme : la structure de réinjection doit être démontrée pour cette carte.

### 4.5 BBP

La transition de Baik–Ben Arous–Péché concerne des modèles de matrices aléatoires perturbées par un signal de faible rang. Il faut spécifier la matrice de bruit, le signal, le rang, l'échelle et la statistique spectrale.

Source de référence : https://doi.org/10.1214/009117905000000233

Le nom \(BBP_{obs}\) n'est pas suffisant. Tant que l'outlier et son modèle nul ne sont pas définis, utiliser « observable spectrale empirique » plutôt que « transition BBP démontrée ».

### 4.6 Réservoirs récurrents

Les Echo State Networks utilisent un réservoir récurrent fixe et un readout entraînable. Le rayon spectral, la norme, la connectivité, le gain d'entrée et la dynamique du réservoir affectent la mémoire et la performance.

- Re-visiting the echo state property (2012) : https://doi.org/10.1016/j.neunet.2012.07.005
- Nonlinear System Modeling with Random Matrices: Echo State Networks Revisited : https://pmc.ncbi.nlm.nih.gov/articles/PMC4107715/
- Computational analysis of memory capacity in echo state networks (2016) : https://doi.org/10.1016/j.neunet.2016.07.012
- Echo State Property upon Noisy Driving Input (2024) : https://doi.org/10.1155/2024/5593925

La littérature soutient l'application à la sélection de réservoirs. Elle ne valide pas les variables composites \(Z\) ou \(\Phi\).

## 5. Audit des relations proposées

| Relation | Statut | Correction / exigence |
|---|---|---|
| \(g_{local}=1/\rho(W)\) | ÉTABLI pour la stabilité locale | Ne pas appeler seuil chaos ou DMFT universel |
| \(H(W)\) | ÉTABLI comme descripteur | Ajouter \(G_K\), résolvante et Lyapunov |
| \(Z=\alpha_w\rho H\) | HYPOTHÈSE | Définir unités, domaine, rôle de \(\alpha_w\) |
| Loi \(BBP_{obs}\) | HYPOTHÈSE empirique | Définir observable, bruit nul, outlier |
| \(\Phi=\log Z-\lambda\log r_{eff}\) | HYPOTHÈSE de classification | Exiger \(Z>0\), préciser \(r_{eff}\) |
| \(\Phi_c=0.773\) | REVENDICATION NON VÉRIFIÉE | Seuil train-only, test externe |
| Loi des spikes | HYPOTHÈSE | Comparer aux modèles additifs et non linéaires |
| \(\Phi_{coupling}=Z+\alpha_w\rho\) | IDENTITÉ ALGÉBRIQUE | Pas une variable explicative indépendante |
| \(G_{max}\) non significatif | REVENDICATION NON VÉRIFIÉE | Définition, puissance, intervalles |
| Fisher quasi singulière | Diagnostic local possible | Standardiser et examiner le spectre |
| MDL proposé | Forme de type BIC | Ne pas appeler MDL universel |

### 5.1 Domaine de la loi logarithmique

La forme :
\[
\log(BBP-\eta)=\log A+\gamma\log Z-\beta/r_{eff}
\]
exige \(BBP-\eta>0\) et \(Z>0\). Si \(H=0\), alors \(Z=0\) pour \(\alpha_w,\rho\) finis. La loi logarithmique n'est pas définie. Ne pas ajouter un pseudocount sans justification ; traiter les matrices normales comme un cas de bord et publier le domaine de validité.

### 5.2 Redondance et utilité prédictive

La redondance informationnelle ne doit pas être inférée d'un seul coefficient. Utiliser le gain prédictif conditionnel hors échantillon :

\[
U_i=MSE_{OOS}(X_{-i})-MSE_{OOS}(X)
\]

Un \(U_i\) proche de zéro signifie que l'ajout de la variable n'améliore pas la prédiction dans ce protocole. Cela ne démontre pas qu'elle est causalement inutile.

### 5.3 Fisher et MDL

La matrice de Fisher dépend de la paramétrisation et de l'échelle. Une faible valeur propre peut signaler une faible identifiabilité locale. Comparer les modèles avec une convention explicite, standardiser les paramètres et examiner les valeurs singulières de la matrice d'information.

\[
BIC=-2\log \hat L+k\log n
\]

La formule communiquée \( -\log p(X|\theta)+(k/2)\log n\) est une forme de type BIC, sous hypothèses régulières, et non une définition universelle du MDL.

## 6. Hypothèses réfutables

| ID | Hypothèse | Test | Réfutation |
|---|---|---|---|
| H01 | \(H=0\) pour les matrices normales | Diagonales et matrices orthogonalement semblables | \(H\) non nul au-delà de l'erreur numérique |
| H02 | À \(\rho\) fixé, \(H\) prédit une partie de \(G_K\) | Famille Jordan-like à \(\rho\) constant | Pas de relation robuste ou forte dépendance à la famille |
| H03 | \(r_{PR}\) et \(r_{ent}\) donnent des prédictions similaires | Réajuster les modèles avec les deux rangs | Coefficients et classement très instables |
| H04 | \(Z\) ajoute une information prédictive | Ablation de \(Z\), comparaison OOS groupée | Gain OOS nul ou négatif |
| H05 | \(\Phi\) prédit un régime dynamique | Label défini par \(\lambda_1>0\), seuil train-only | Performance externe proche du hasard ou seuil dérivant |
| H06 | \(\Phi_c\) est transférable | Leave-one-generator-out et leave-one-N-out | Seuil ou performance dérive fortement |
| H07 | Le rayon spectral ne suffit pas à prédire la dynamique non normale | Matrices appariées sur \(\rho\), variation de non-normalité | Pas de différence dynamique reproductible |
| H08 | La loi \(BBP_{obs}\) est transférable | Observable et null BBP définis, nouveaux générateurs | Résidus structurés ou paramètres instables |
| H09 | La sélection par indicateurs améliore un ESN | Comparaison au réglage par \(\rho\) seul | Pas de gain tâche/coût hors échantillon |

Le script implémente les mesures et la génération des cas synthétiques pour H01, H02, H05 et des éléments de H06/H07. Il ne calcule pas \(BBP_{obs}\), car sa définition expérimentale n'a pas été fournie.

## 7. Application proposée

### 7.1 Sélection de réservoirs récurrents

Construire un sélecteur de matrices \(W\) pour Echo State Networks. L'objectif n'est pas de maximiser la non-normalité. Il faut équilibrer :
- mémoire utile ;
- capacité de prédiction ;
- robustesse aux perturbations ;
- amplification transitoire ;
- stabilité dynamique ;
- coût de calcul.

Pipeline :
1. Générer plusieurs matrices candidates \(W_i\).
2. Calculer \(\rho(W_i)\), \(\|W_i\|_2\), \(H(W_i)\), \(r_{PR}\), \(r_{ent}\), \(G_K\) et résolvante.
3. Simuler avec les mêmes entrées et les mêmes graines.
4. Mesurer la mémoire par délai, la précision de prédiction et la robustesse.
5. Mesurer le plus grand exposant de Lyapunov sur les trajectoires.
6. Comparer un sélecteur fondé sur \(\rho\) seul à un sélecteur enrichi par les mesures non normales.
7. Évaluer sur des séries temporelles jamais utilisées pour le réglage.

Fonction objectif candidate :

\[
J(W)=E_{pred}+\mu_1G_K+\mu_2\max(0,\lambda_1)+\mu_3C_{compute}
\]

Cette fonction est une proposition de conception. Les poids \(\mu_i\) doivent être choisis sur validation et non sur test. Il faut ajouter une contrainte de mémoire minimale si la tâche exige une mémoire longue.

### 7.2 Surveillance industrielle possible

Surveillance d'équipements par séries temporelles : vibrations, courant, température, pression. Le modèle peut produire deux diagnostics distincts :
- anomalie des signaux ou des résidus ;
- fragilité dynamique du modèle récurrent.

Ne pas confondre une anomalie interne du modèle avec une panne physique. Toute application industrielle exige une validation sur données réelles annotées, un contrôle des faux positifs et une procédure de sécurité indépendante.

## 8. Protocole expérimental

### 8.1 Découpage des données

Utiliser des groupes disjoints par générateur, graine et famille de matrices :
- train : estimation des coefficients et du seuil ;
- validation : choix des variantes et hyperparamètres ;
- test externe : générateurs et dimensions jamais vus.

Le seuil \(\Phi_c\) doit être choisi uniquement sur train. Toute transformation, normalisation, sélection de variables ou choix de seuil doit être ajusté sur train seulement.

### 8.2 Comparaisons de modèles

Comparer sur les mêmes partitions :

\[
M_1: y\sim H+\alpha_w+\rho+r_{eff}
\]
\[
M_2: y\sim Z+r_{eff}
\]
\[
M_3: y\sim Z+H+\alpha_w+\rho+r_{eff}
\]
\[
M_4: y\sim Z+\alpha_w\rho+r_{eff}
\]

Publier :
- MSE et MAE train/validation/test ;
- \(R^2\) hors échantillon ;
- intervalles bootstrap groupés ;
- résidus par générateur et dimension ;
- stabilité des coefficients ;
- performances des ablations ;
- coût de calcul et mémoire.

### 8.3 Répétitions et puissance

Un petit nombre de graines sert à déboguer, pas à établir une loi. Déterminer le nombre de répétitions par une analyse de puissance ou par la précision des intervalles de confiance. Publier toutes les graines, y compris les échecs.

### 8.4 Observable BBP

Avant d'ajuster la loi, écrire une spécification :
- matrice observée (W, covariance d'états, covariance de résidus, autre) ;
- modèle nul de bruit ;
- modèle de signal et rang ;
- statistique (valeur propre, valeur singulière, ratio, outlier) ;
- règle de détection ;
- seuil et correction de multiplicité.

Sans cette fiche, H08 reste bloquée.

## 9. Scripts et exécution

Le script [scripts/rnn_hypothesis_tests.py](../scripts/rnn_hypothesis_tests.py) utilise uniquement NumPy.

Installation :
\`\`\`bash
python -m pip install -r requirements.txt
\`\`\`

Exécution standard :
\`\`\`bash
python scripts/rnn_hypothesis_tests.py --out results/run_001 --n 32 64 --seeds 0 1 2
\`\`\`

Exécution plus large :
\`\`\`bash
python scripts/rnn_hypothesis_tests.py --out results/run_full --n 32 64 128 --seeds 0 1 2 3 4 5 --gains 0.5 0.7 0.9 1.1 1.3 1.5 --strengths 0 0.05 0.1 0.2 0.4 0.8
\`\`\`

Fichiers produits :
- \`metrics.csv\` : une ligne par famille, taille, seed et gain ;
- \`summary.json\` : paramètres, statuts et limites.

### Limites du script

- La carte tanh autonome n'est pas la DMFT SCS continue.
- L'exposant de Lyapunov est une estimation finie sur une trajectoire.
- Le scan en \(g\) est grossier ; raffiner près des passages par zéro.
- Le pseudospectre est représenté par un maximum de résolvante sur une grille du cercle unité, pas par l'intégrale annoncée.
- \(\Phi\) est calculé avec \(\lambda=-0.07\) comme valeur candidate communiquée, pas comme valeur réestimée.
- Le script ne prétend pas reproduire \(R^2=0.997\), 99,2 % ou les coefficients BBP.
- Les matrices synthétiques ne démontrent aucune performance industrielle.

## 10. Critères de décision

### ACCEPT d'une loi empirique restreinte si

1. l'observable est définie avant l'analyse ;
2. le protocole est préenregistré ;
3. les scores OOS sont reproduits par plusieurs graines ;
4. les résultats survivent à des générateurs et dimensions jamais vus ;
5. les coefficients et le seuil ont des intervalles de confiance stables ;
6. les ablations montrent un gain réel ;
7. les matrices normales et cas limites sont traités explicitement.

### ACCEPT d'une frontière de phase si

En plus des points précédents, une observable dynamique indépendante change au voisinage du seuil : exposant de Lyapunov, temps de relaxation, autocorrélation ou autre grandeur préspécifiée. Une simple précision de classification ne suffit pas.

### REVISE / REJECT

- REVISE si le modèle prédit bien dans un domaine restreint mais ne transfère pas.
- REJECT la prétention universelle si les paramètres ou le seuil dérivent systématiquement sous changement de générateur/dimension.
- REJECT le lien BBP classique si aucun modèle spike + bruit ne correspond à l'observable mesurée.

## 11. Littérature et sources

### Fondations et articles évalués par les pairs

1. H. Sompolinsky, A. Crisanti, H. J. Sommers (1988). “Chaos in Random Neural Networks.” *Physical Review Letters*, 61, 259–262. DOI : https://doi.org/10.1103/PhysRevLett.61.259  
   Page APS : https://journals.aps.org/prl/abstract/10.1103/PhysRevLett.61.259  
   Texte intégral : https://harvest.aps.org/v2/journals/articles/10.1103/PhysRevLett.61.259/fulltext

2. I. B. Yildiz, H. Jaeger, S. J. Kiebel (2012). “Re-visiting the echo state property.” *Neural Networks*, 35, 1–9. DOI : https://doi.org/10.1016/j.neunet.2012.07.005  
   PubMed : https://pubmed.ncbi.nlm.nih.gov/22885243/

3. “Nonlinear System Modeling with Random Matrices: Echo State Networks Revisited” (2014). Texte intégral : https://pmc.ncbi.nlm.nih.gov/articles/PMC4107715/

4. I. Farkaš, R. Bosák, P. Gergeľ (2016). “Computational analysis of memory capacity in echo state networks.” *Neural Networks*, 83, 109–120. DOI : https://doi.org/10.1016/j.neunet.2016.07.012

5. “Echo State Property upon Noisy Driving Input” (2024). DOI : https://doi.org/10.1155/2024/5593925

6. “Effects of spectral radius and settling time in the performance of echo state networks” (2009). DOI : https://doi.org/10.1016/j.neunet.2009.03.021  
   PubMed : https://pubmed.ncbi.nlm.nih.gov/19423285/

### BBP et matrices aléatoires

7. J. Baik, G. Ben Arous, S. Péché (2005). “Phase transition of the largest eigenvalue for nonnull complex sample covariance matrices.” *Annals of Probability*, 33(5), 1643–1697. DOI : https://doi.org/10.1214/009117905000000233

8. F. Benaych-Georges, R. R. Nadakuditi (2011). “The eigenvalues and eigenvectors of finite, low rank perturbations of large random matrices.” *Advances in Mathematics*, 227(1), 494–521. DOI : https://doi.org/10.1016/j.aim.2011.02.007  
   Prépublication : https://arxiv.org/abs/0910.2120

### Non-normalité et dynamique récente

9. D. Sornette, V. R. Saiprasad, V. Troude (2026). “Non-Normal Route to Chaos.” arXiv:2603.08191. Prépublication ; ne pas la présenter comme article évalué par les pairs sans vérification de son statut.  
   https://arxiv.org/abs/2603.08191

### Ouvrages et rapport technique

10. L. N. Trefethen & M. Embree (2005). *Spectra and Pseudospectra: The Behavior of Nonnormal Matrices and Operators.* Princeton University Press.  
    https://press.princeton.edu/books/hardcover/9780691119465/spectra-and-pseudospectra

11. R. A. Horn & C. R. Johnson (2013). *Matrix Analysis*, 2nd edition. Cambridge University Press.  
    https://doi.org/10.1017/CBO9781139020411

12. H. Jaeger (2001/2002). “The Echo State Approach to Analysing and Training Recurrent Neural Networks.” GMD Report 148.  
    https://www.ai.rug.nl/minds/uploads/EchoStatesTechRep.pdf

Les sources sont de niveaux différents : articles évalués par les pairs, livres de référence, rapport technique et prépublication arXiv. Les résultats d'une prépublication doivent être considérés comme provisoires.

## 12. Limites et données à fournir

Pour reproduire les résultats annoncés, ajouter au dépôt :

1. les matrices \(W\) ou leurs générateurs exacts ;
2. les graines et paramètres de génération ;
3. la définition exacte de \(\alpha_w\), \(H\), \(r_{eff}\) et \(BBP_{obs}\) ;
4. les observations brutes et unités ;
5. les scripts d'ajustement ;
6. le manifeste train/validation/test, avec groupe/générateur/seed ;
7. la procédure de sélection de \(\Phi_c\) ;
8. les sorties complètes et versions des dépendances ;
9. les échecs et exclusions ;
10. les résultats par matrice.

### Verdict final

**REVISE — noyau expérimental exploitable ; loi BBP et frontière Φ non validées.**

La priorité scientifique est de vérifier si \(H\), \(r_{eff}\) et \(\Phi\) prédisent une dynamique mesurée indépendamment, au-delà de \(\rho(W)\), de \(\|W\|_2\), de la saturation et de la famille de génération.

La priorité applicative est la sélection de réservoirs récurrents pour la prédiction de séries temporelles. Le bénéfice doit être démontré sur précision, mémoire, robustesse et coût, contre un baseline réglé par rayon spectral seul.
