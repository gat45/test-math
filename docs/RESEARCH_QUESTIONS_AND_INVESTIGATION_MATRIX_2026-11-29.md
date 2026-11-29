# Matrice générale des questions de recherche et axes d'investigation

- Date : 2026-11-29
- Dépôt : https://github.com/gat45/test-math
- Branche : main
- Périmètre : RNN discrètes, DMFT, non-normalité, pseudospectre, rang effectif, modèles Ψ/Φ, hypothèse BBP et sélection de réservoirs.
- Statut : programme de recherche réfutable. Les expériences listées ne sont pas déclarées exécutées.

## 0. Règles de preuve

Statuts obligatoires : ÉTABLI MATHÉMATIQUEMENT, IMPLÉMENTÉ, TESTÉ LOGICIELLEMENT, OBSERVÉ SYNTHÉTIQUEMENT, REPRODUIT, VALIDÉ HORS ÉCHANTILLON, INCONNU / NON TESTÉ, RÉFUTÉ DANS LE DOMAINE TESTÉ.

Ne jamais transformer « code présent » en « résultat démontré ». Conserver les résultats négatifs. Aucun chiffre historique ne doit être repris comme fait sans données brutes, manifeste et reproduction.

## 1. Définitions verrouillées

Carte discrète :

\[
x_{t+1}=\tanh(gWx_t)
\]

\[
\rho(W)=\max_i|\lambda_i(W)|
\]

\[
H(W)=\frac{\|W^TW-WW^T\|_F}{\|W\|_F^2}
\]

Pour une matrice complexe, utiliser l'adjoint. Le cas W=0 doit être défini séparément.

\[
r_{\rm PR}=\frac{(\sum_i\sigma_i^2)^2}{\sum_i\sigma_i^4}
\]

\[
r_{\rm ent}=\exp(-\sum_i p_i\log p_i),\quad p_i=\sigma_i/\sum_j\sigma_j
\]

\[
Z=\alpha_w\rho(W)H(W)
\]

\[
\Psi(W)=A Z^\gamma\exp(-\beta/r_{\rm eff})
\]

\[
BBP_{\rm obs}=\Psi(W)+\eta
\]

\[
\Phi=\log Z-\lambda\log r_{\rm eff}
\]

Les coefficients historiques annoncés A=2.099, gamma=0.650, beta=0.800, lambda=-0.07, Phi_c=0.773, R²≈0.997 et précision 99,2 % sont des revendications à reproduire, pas des paramètres validés.

Domaine : log(Z) exige Z>0. Si H=0, alors Z=0. Ne pas masquer ce cas avec un pseudocount arbitraire.

### Variantes de Z non interchangeables

- Z_RNN = alpha_w rho(W) H(W) : formule principale.
- Z_SVD = sigma_1 / (median(sigma_i)+epsilon) : contraste de valeurs singulières exploratoire.
- Z_norm = rho(W) / median(abs(lambda_i(W))) : normalisation spectrale proposée pour ESN.

Tout changement de définition impose un nouveau nom, un nouvel ajustement et une validation indépendante.

## 2. Registre des questions

### A. Fondations spectrales et algèbre linéaire

- Q01 — Rayon spectral : calcul exact et stable pour matrices réelles, complexes, défectives et mal conditionnées ?
- Q02 — Normalité : H est-il nul à la précision numérique pour les matrices normales construites par similarité orthogonale/unitaire ?
- Q03 — Échelle : comment H, Z, rangs, gains et résolvantes changent-ils sous W → cW ?
- Q04 — Complétude : deux matrices de même rho et H peuvent-elles avoir des gains transitoires très différents ?
- Q05 — Conditionnement : sensibilité des valeurs propres et singulières aux perturbations numériques ?
- Q06 — Similarité : quels descripteurs sont invariants par similitude, transformation orthogonale, permutation et changement de base ?
- Q07 — Henrici : relations avec distance à la normalité, défaut de diagonalisation et conditionnement des vecteurs propres ?
- Q08 — Rang effectif : PR ou rang entropique pour chaque cible prédictive ?

### B. Pseudospectre et amplification transitoire

- Q09 — Puissances : courbe complète k → ||(gW)^k||_2, pas seulement son maximum ?
- Q10 — Horizon : conclusions robustes au choix de K, du pas et de la précision ?
- Q11 — Résolvante : stabilité de ||(zI-W)^-1||_2 selon contours et maillages ?
- Q12 — Pseudospectre : géométrie des ensembles sigma_epsilon(W), relation avec H et G_K ?
- Q13 — Kreiss : convergence numérique de la constante et respect des bornes ?
- Q14 — Prédiction : H, résolvante et rang ajoutent-ils une information hors échantillon au-delà de rho et ||W||_2 ?
- Q15 — Transitoire/asymptotique : matrices appariées avec même spectre mais amplification distincte ?

### C. Dynamique non linéaire, stabilité et chaos

- Q16 — Stabilité locale : retrouver g_local=1/rho(W) pour l'origine, si rho>0 ?
- Q17 — Contraction : ||gW||_2<1 prédit-il la contraction globale et avec quelle conservativité ?
- Q18 — Lyapunov : convergence avec temps, burn-in, répétitions et conditions initiales ?
- Q19 — Seuils : seuil de Lyapunov distinct du seuil local et du seuil de contraction ?
- Q20 — Bassins : nombre de points fixes, cycles, attracteurs et bassins pour une même matrice ?
- Q21 — Saturation : distribution de 1-x_(t+1,i)^2 explique-t-elle l'écart entre gW et le jacobien tangent ?
- Q22 — Conditions initiales : régimes robustes aux amplitudes, orientations et distributions de x0 ?
- Q23 — Durée : faux seuils éliminés par trajectoires longues et burn-in suffisant ?
- Q24 — DMFT : quelles prédictions s'appliquent à cette carte discrète et sous quelles hypothèses d'ensemble et de limite N→∞ ?
- Q25 — Réinjection : non-normalité seule suffisante ou structure particulière de réinjection et saturation nécessaire ?

### D. Modèle Ψ et observable BBP

- Q26 — Cible : quelle quantité exacte est BBP_obs : outlier, écart au bulk, gain, résolvante ou autre ?
- Q27 — Modèle nul : distribution de bruit, rang du signal, force du spike et statistique de détection ?
- Q28 — Ajustement : A, gamma et beta sont-ils identifiables séparément ?
- Q29 — Baselines : Ψ améliore-t-elle rho+r_eff, Z seul et modèles multivariés ?
- Q30 — Ablation Z : supprimer Z réduit-il la performance hors échantillon ?
- Q31 — Ablation rang : supprimer r_eff réduit-il la performance ?
- Q32 — Rang alternatif : PR et rang entropique conduisent-ils aux mêmes conclusions ?
- Q33 — Offset : eta est-il nécessaire, stable et estimable sans fuite ?
- Q34 — Domaine : les matrices normales H=0 forment-elles une limite cohérente ou faut-il un modèle à branches ?
- Q35 — Échelle : paramètres invariants après normalisation de W, rho ou alpha_w ?
- Q36 — Généralisation : loi valide sur familles et dimensions absentes de l'ajustement ?
- Q37 — Résidus : structure par N, famille, seed, gain, rho, H, rang ou conditionnement ?
- Q38 — Incertitude : bootstrap groupé par matrice couvre-t-il paramètres et prédictions ?
- Q39 — Falsification : matrices de même Z et r_eff mais cible très différente ?
- Q40 — Causalité : interventions sur non-normalité modifient-elles la cible après appariement du spectre et des covariables ?

### E. Frontière Φ et classification

- Q41 — Label : quel label indépendant définit le régime, par exemple lambda_1>0 avec zone d'indécision ?
- Q42 — Seuil : Phi_c=0.773 choisi uniquement sur train et transférable ?
- Q43 — Coefficient : lambda=-0.07 stable entre familles, dimensions et seeds ?
- Q44 — Calibration : probabilité calibrée selon Brier, log-loss, sensibilité et spécificité ?
- Q45 — Déséquilibre : scores équilibrés et PR-AUC confirment-ils l'accuracy brute ?
- Q46 — Zone grise : marge autour du seuil pour incertitude et Lyapunov proche de zéro ?
- Q47 — Comparaison : Φ surpasse-t-elle rho, ||W||_2, H ou r_eff seuls ?
- Q48 — Transfert : frontière stable en LOFO, LODO et sur matrices réelles ?

### F. Statistiques, sélection de modèles et causalité

- Q49 — Fuite : aucune matrice source partagée entre train et test, tous gains et répétitions confondus ?
- Q50 — Nested CV : hyperparamètres et sélection de variables dans une boucle interne ?
- Q51 — Bootstrap : rééchantillonnage par matrice, famille ou niveaux hiérarchiques ?
- Q52 — Multiplicité : contrôle des tests multiples sur métriques, familles et gains ?
- Q53 — Puissance : nombre de matrices indépendantes nécessaire pour détecter un effet minimal ?
- Q54 — Incertitude : intervalles, distributions et tailles d'effet, pas seulement p-values ?
- Q55 — Colinéarité : identifiabilité, condition de la matrice de design et stabilité sous régularisation ?
- Q56 — Modèles : OLS, robuste, ridge, modèles non linéaires parcimonieux et hiérarchiques ?
- Q57 — Critères : erreur OOS, BIC/AIC sous hypothèses adaptées et complexité ; ne pas appeler toute pénalisation MDL.
- Q58 — Causalité : distinguer importance prédictive, médiation, causalité et intervention.

### G. Familles de matrices et généralisation

- Q59 — Contrôles : matrices normales, diagonales, orthogonales et symétriques donnent-elles les limites attendues ?
- Q60 — Jordan : relation entre cisaillement, défaut de normalité et amplification à spectre fixé ?
- Q61 — Aléatoire : résultats robustes aux lois de variance et corrélations gaussiennes ?
- Q62 — Creux : influence densité, degré moyen et structure de graphe ?
- Q63 — Faible rang : effet du signal faible rang + bruit sur bulk, outliers, résolvante et Ψ ?
- Q64 — Bloc : matrices à blocs, hiérarchiques, modulaires ou réciproques ?
- Q65 — Réelles : matrices issues de tâches réelles confirment-elles les tendances synthétiques ?
- Q66 — Appariement : comparer les familles à rho, norme, dimension et rang contrôlés ?
- Q67 — Taille : relations stables avec N ou effets de taille finie ?

### H. Application ESN / réservoirs

- Q68 — Mémoire : descripteurs prédisent-ils memory capacity et mémoire à plusieurs délais ?
- Q69 — Prédiction : indicateurs spectraux prédisent-ils l'erreur sur tâches temporelles hors distribution ?
- Q70 — Robustesse : matrices résistantes au bruit d'entrée, d'état et aux perturbations de poids ?
- Q71 — Coût : gain de performance justifie-t-il temps, latence et mémoire ?
- Q72 — Réglage : Ψ ou Φ réduit-il le nombre d'essais d'hyperparamètres ?
- Q73 — Généralisation tâche : transfert entre tâches, distributions et longueurs de séquence ?
- Q74 — Readout : effet conservé après contrôle du readout, régularisation et taille d'entraînement ?
- Q75 — Opérationnel : sélection utile sous dérive, données manquantes et changement de distribution ?

### I. Reproductibilité, calcul et qualité logicielle

- Q76 — Seeds : toutes les étapes stochastiques sont-elles déterministes et documentées ?
- Q77 — Manifeste : chaque ligne est-elle traçable à matrix_id, famille, dimension, seed, gain, alpha et version ?
- Q78 — Numérique : float32/float64 et bibliothèques différentes donnent-ils les mêmes conclusions ?
- Q79 — Référence : cas de petite dimension vérifiable par calcul exact ?
- Q80 — Performance : coûts temps/mémoire des eigensolvers, SVD, résolvante, Lyapunov et bootstrap ?
- Q81 — Échec : NaN, singularités, non-convergences et folds insuffisants rapportés sans suppression silencieuse ?
- Q82 — Artefacts : chaque run conserve configuration, commit, environnement, données brutes, logs et résumé ?
- Q83 — CI : smoke tests séparés des campagnes longues ?
- Q84 — Publication : scripts régénèrent-ils tableaux et figures à partir des artefacts versionnés ?

## 3. Axes transversaux à appliquer

1. Dimension : petites matrices exactes, tailles intermédiaires et grandes.
2. Familles : normales, symétriques, orthogonales, Jordan, gaussiennes, creuses, faible rang + bruit, blocs et données réelles.
3. Spectre : rayon, distribution, gap, multiplicité et défauts.
4. Non-normalité : Henrici, conditionnement des vecteurs propres, distance à normalité.
5. Valeurs singulières : sigma_max, conditionnement, PR et rang entropique.
6. Dynamique : gain, durée, burn-in, conditions initiales, trajectoires et Lyapunov.
7. Transitoire : horizon, puissances, résolvante, pseudospectre et Kreiss.
8. Saturation : dérivée tanh, amplitude des états et taux de saturation.
9. Statistiques : seeds, répétitions, groupes, bootstrap, IC et tests multiples.
10. Généralisation : LOFO, LODO, splits temporels et jeu externe.
11. Ablations : retirer chaque descripteur et chaque bloc de variables.
12. Coût : temps, mémoire, stabilité numérique et coût par prédiction.
13. Sensibilité : normalisation, précision flottante, hyperparamètres et cible.
14. Négatifs : conserver échecs, folds non estimables et hypothèses réfutées.

## 4. Priorités et livrables

| Priorité | Paquet | Livrable | Clôture |
|---|---|---|---|
| P0 | Définition des observables | Contrat cible + modèle nul | Cible mesurable et reproductible |
| P0 | Exactitude numérique | Tests analytiques | Conformité aux solutions connues |
| P0 | Fuite de données | Audit des groupes | Aucun matrix_id partagé |
| P0 | Génération | Manifeste | Seed et paramètres traçables |
| P1 | Dynamique | Courbes Lyapunov/gain | Convergence documentée |
| P1 | Transitoire | G_K, résolvante, pseudospectre | Sensibilité connue |
| P1 | Ψ | Baselines, ablations, LOFO/LODO | Gain OOS avec IC |
| P1 | Φ | Classification calibrée | Seuil train-only |
| P2 | Bootstrap | IC par groupes | Couverture étudiée |
| P2 | Généralisation | Familles et dimensions non vues | Pas de fuite |
| P2 | BBP | Construction spike + null | Outlier défini |
| P3 | ESN | Benchmark de tâches | Gain qualité/coût |
| P3 | Données réelles | Dataset indépendant | Reproduction indépendante |

## 5. Contrat de données minimal

Chaque observation doit contenir au minimum :
- matrix_id stable ; family ; n ; seed ;
- alpha_w et sa définition ; gain ;
- rho ; H et version de sa définition ;
- r_eff_pr et r_eff_entropy dans des colonnes distinctes ;
- sigma_max, norme spectrale et conditionnement si calculables ;
- Gmax, horizon et convention sur k=0 ;
- résolvante, contour, grille et norme ;
- Lyapunov, répétitions, durée, burn-in et initialisation ;
- cibles indépendantes ;
- commit, versions Python/NumPy/SciPy et configuration ;
- statut de convergence et raison d'échec.

Ne jamais réutiliser r_eff sans préciser sa définition.

## 6. Comparateurs obligatoires

Pour Ψ :
- B0 : moyenne train.
- B1 : rho + r_eff.
- B2 : Z seul.
- B3 : H + rho + r_eff.
- MΨ : A Z^gamma exp(-beta/r_eff).
- MΨ+eta : seulement si la cible justifie l'offset.
- Mflex : modèle multivarié parcimonieux.

Pour Φ : seuil Lyapunov train-only, rho seul, norme seule, H seul, r_eff seul, Φ avec seuil train-only et modèle multivarié calibré.

Pour la dynamique, distinguer seuil local, borne suffisante de contraction, changement de signe Lyapunov, amplification transitoire et attracteur.

## 7. Boucle de vérification obligatoire

1. Spécifier quantité, unités, domaine et prédiction.
2. Pré-enregistrer cible, métrique, split et critères.
3. Construire contrôles positifs, négatifs et cas limites.
4. Tester cas analytiques et tests unitaires.
5. Exécuter campagne synthétique avec manifeste et seeds.
6. Valider par groupes entiers, LOFO et LODO.
7. Comparer aux baselines et ablations.
8. Quantifier incertitude et effets de taille.
9. Auditer résidus, fuites, sensibilité et échecs.
10. Reproduire sur seconde génération ou jeu indépendant.
11. Décider ACCEPT, REVISE ou REJECT.
12. Commiter code, tests, données légères, rapports et conclusion.

Un smoke test CI réussi ne vaut pas validation scientifique.

## 8. Sources à recroiser

- Sompolinsky, Crisanti & Sommers (1988), DMFT : https://doi.org/10.1103/PhysRevLett.61.259
- Yildiz, Jaeger & Kiebel (2012), Echo State Property : https://doi.org/10.1016/j.neunet.2012.07.005
- Baik, Ben Arous & Péché (2005), BBP : https://doi.org/10.1214/009117905000000233
- Benaych-Georges & Nadakuditi (2011), outliers : https://arxiv.org/abs/0910.2120
- Trefethen & Embree, Spectra and Pseudospectra : https://press.princeton.edu/books/hardcover/9780691119465/spectra-and-pseudospectra
- Régimes d'amplification transitoire : https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1010365
- Coding with transient trajectories in RNN : https://pmc.ncbi.nlm.nih.gov/articles/PMC7043794/
- Model-free prediction with RNN : https://journals.aps.org/prresearch/abstract/10.1103/PhysRevResearch.1.033056
- ArXiv recherche non-normal RNN : https://arxiv.org/search/?query=non-normal+recurrent+neural+networks&searchtype=all
- GitHub : https://github.com/
- Hugging Face : https://huggingface.co/
- ByHand.ai : https://www.byhand.ai/

Ces références guident les tests. Elles ne valident pas les formules composites du projet.

## 9. Critères d'acceptation scientifique

Accepter une formule seulement si sa cible est indépendante des prédicteurs, si elle bat les baselines hors échantillon, si les groupes ne fuient pas, si LOFO/LODO sont stables, si les paramètres sont identifiables, si les résidus sont acceptables, si les ablations confirment les termes et si une seconde source de données reproduit les résultats.

Sinon : REVISE ou REJECT, même avec un excellent R² train.

## 10. Conclusion actuelle

Le socle mathématique local et les outils spectraux sont définissables. Ψ, Φ, les seuils historiques et l'interprétation BBP restent des hypothèses. Priorité : définir les observables, verrouiller les splits par matrice, comparer les baselines, puis tester la généralisation sur familles et dimensions jamais vues.

Mettre à jour le statut de chaque question avec un commit, un artefact, une configuration et un résultat vérifiable.


### J. ESN, NARMA-10 et spectre complet de Lyapunov

- Q85 — NARMA-10 : les familles de matrices donnent-elles des NMSE différents à dimension, rayon, Win, entrée et ridge contrôlés ?
- Q86 — Sélection : Ψ ou Φ prédit-elle le NMSE hors famille mieux que rho seul et que (rho,H,r_PR) ?
- Q87 — Spectre conditionnel : Benettin-QR retrouve-t-il les N exposants sur la trajectoire ESN pilotée, avec convergence temporelle et contrôles analytiques ?
- Q88 — Largeur chaotique : Ψ prédit-elle N+, la fraction positive, la somme positive, la largeur, la participation positive ou la dimension de Kaplan–Yorke ?
- Q89 — Dynamique effective : les descripteurs de J_t=D_t W prédisent-ils mieux le spectre conditionnel que les descripteurs statiques de W ?

Statut initial Q85–Q89 : INCONNU / NON TESTÉ. Le code et les tests logiciels ne constituent pas des résultats expérimentaux.

### Contrat de données ESN / Lyapunov

Chaque observation doit inclure matrix_id, obs_id, famille, dimension, seed matrice, seed entrée, répétition, rho cible et mesuré, H, r_PR, Z, Ψ, Φ, input scale, ridge, washout, longueurs train/test, NMSE, tolérance zéro, N exposants, N+, fraction positive, somme positive, largeur positive, participation positive, dimension Kaplan–Yorke, convention driven/autonomous, nombre de pas QR, versions et commit.

Le spectre complet doit être conservé. Ne jamais archiver seulement lambda_max ou N+.

### Boucle de vérification ESN

1. Vérifier l'alignement temporel de la cible NARMA-10.
2. Contrôler les générateurs de matrices et le rayon spectral.
3. Contrôler Benettin-QR sur I et cI.
4. Comparer QR chaque pas et QR espacée.
5. Étudier convergence avec durée et washout.
6. Sensibiliser le seuil de positivité.
7. Garder les répétitions d'une matrice dans un seul fold.
8. Comparer rho seul, descripteurs, Ψ, Φ et modèle combiné.
9. Faire LOFO, LODO, nested CV et bootstrap par matrice.
10. Reproduire les résultats avec une seconde implémentation.
11. Conserver les échecs et les familles non estimables.
12. Séparer CI logicielle et validation scientifique.


### G. Reproductibilité, validation externe et angles morts (Q90–Q101)

- Q90 — H(0) : convention H(0)=0 appliquée et testée dans tous les modules, y compris les matrices complexes ?
- Q91 — Complexes : aucun cast réel silencieux ; toutes les adjointes utilisent W* et les normes conservent les composantes imaginaires ?
- Q92 — Résolvante : tous les modules utilisent-ils le même observable max_theta ||(zI-W)^-1||_2 sur |z|=(1+delta)rho, avec delta, maillage et traitement rho=0 documentés ?
- Q93 — Pseudo-réplication : matrix_id identifie-t-il W indépendamment de alpha_w, gain et répétitions ?
- Q94 — Nested CV : tous les choix d'hyperparamètres sont-ils faits dans les folds internes, avec séparation groupée par matrice ?
- Q95 — Zone marginale : les exposants dans [-epsilon,+epsilon] sont-ils classés indéterminés plutôt que forcés en classe binaire ?
- Q96 — Déséquilibre : balanced accuracy, sensibilité, spécificité, PR-AUC et prévalence sont-elles rapportées ; accuracy seule interdite ?
- Q97 — Saturation : les statistiques de D_t=diag(1-x[t+1]^2) expliquent-elles les écarts entre g*rho(W) et le spectre tangent ?
- Q98 — BBP : l'ensemble nul, la perturbation, la statistique d'outlier et la loi limite sont-ils cohérents avec le modèle réel choisi (Wigner, covariance, Ginibre) ?
- Q99 — Causalité : des interventions appariées gardent-elles le spectre fixé et modifient-elles H, Gmax, résolvante et Lyapunov ?
- Q100 — Attracteurs : bassins, cycles, dimension de Kaplan–Yorke et spectre complet sont-ils étudiés au-delà de lambda_max ?
- Q101 — Données externes : les conclusions persistent-elles sur matrices et tâches réelles, avec manifeste et splits reproductibles ?

Ces questions sont un programme de recherche. Leur présence dans le registre ne signifie pas que les expériences sont exécutées.


### K. Produits ordonnés de Jacobiennes et réinjection (Q102–Q104)

- Q102 — Croissance ordonnée : les produits temporels de Jacobiennes (J_{t+L-1}\cdots J_t) prédisent-ils les régimes dynamiques mieux que les statistiques à un pas ?
- Q103 — Réordonnancement : à Jacobiennes identiques, l'ordre temporel réel produit-il une croissance différente de permutations aléatoires, de l'ordre inverse et de contrôles par blocs ?
- Q104 — Transfert : les effets de réordonnancement se transfèrent-ils entre familles de matrices, dimensions et régimes pilotés/autonomes ?

Statut initial Q102–Q104 : INCONNU / NON TESTÉ. Le diagnostic de produits ordonnés est implémenté, mais aucune campagne avec Jacobiennes réelles du projet n'est validée.

## 5.1 Audit complémentaire — PSI_Q et quantification des poids (2026-11-29)

Voir [rapport détaillé](PSI_QUANTIZATION_AUDIT_2026-11-29.md) et [script déterministe](../scripts/psi_quantization_audit.py).

Résultats rapportés par l'utilisateur sur 84 matrices synthétiques, non reproduits indépendamment lors de l'intégration :
- Spearman(PSI_Q, E4) = -0.1924 ; Spearman(Z, E4) = -0.1982.
- Spearman(PSI_Q, Z) = +0.996701.
- Spearman(E4, E8) = +0.985058.
- Pearson(CREST, E4) = -0.297642.

Décision : l'apport marginal de r_eff dans PSI_Q n'est pas démontré. PSI_Q n'est pas validé comme prédicteur de l'erreur de reconstruction des poids. CREST reste non validé. Aucune conclusion fonctionnelle LLM n'est permise.

Corrections méthodologiques du script versionné :
- seeds entiers stables au lieu de hash(kind) ;
- matrices orthogonales rectangulaires construites avec lignes ou colonnes orthonormales ;
- modes INT4 asymétrique historique et symétrique explicitement séparés.

Investigations suivantes :
1. ablation conditionnelle PSI_Q contre Z et r_eff, avec validation leave-one-family-out ;
2. bootstrap groupé par matrice ;
3. erreur fonctionnelle sur activations ;
4. KL logits, perplexité et qualité de tâche sur Transformer réel, par tenseur et couche.

Ne pas confondre erreur des poids et sensibilité fonctionnelle. Les chiffres initiaux restent étiquetés RAPPORTÉS, pas REPRODUITS.

### Contrôle fonctionnel synthétique — 84 matrices

Script : `scripts/psi_functional_quantization_audit.py`.
Cible : (E_X=\|XW-XQ_4(W)\|_F/\|XW\|_F), avec activations gaussiennes, clairsemées et corrélées de rang 16.

Résultats locaux : Spearman(E4,E_X) = 0.9918 (gaussienne), 0.9750 (clairsemée), 0.7725 (corrélée). PSI_Q reste faiblement associé à E_X : -0.1913, -0.1908 et -0.1576 respectivement. Ce contrôle suggère que la distribution des activations modifie le classement, mais il ne valide pas un Transformer ni la propagation multi-couches.

La CI compile et exécute maintenant les deux scripts. Les résultats CI doivent être consultés avant de marquer les tests comme validés.


## 15. Recherche multi-facteurs et interactions (2026-11-29)

Questions MF01–MF12 :
- MF01 — Les interactions entre groupes de quantification améliorent-elles le classement ?
- MF02 — La sensibilité change-t-elle selon les précisions amont ?
- MF03 — Les erreurs propagées s'additionnent-elles ?
- MF04 — Des interactions d'ordre 3 existent-elles ?
- MF05 — Les modes singuliers sont-ils associés à des groupes spécifiques ?
- MF06 — Les termes hors diagonale changent-ils la conclusion ?
- MF07 — Le score JVP améliore-t-il InfoQ, GPTQ et AWQ à budget égal ?
- MF08 — Shapley améliore-t-il le classement par rapport au plan 2×2 ?
- MF09 — Le changement de routage MoE explique-t-il une partie de la perte ?
- MF10 — Les interactions se transfèrent-elles à un deuxième modèle ?
- MF11 — Les résultats survivent-ils à la correction de multiplicité ?
- MF12 — Le coût de mesure annule-t-il le gain ?

Scripts :
- scripts/factor_interaction_discovery.py : effets principaux, interactions par paires, split groupé, holdout, permutation maxT exploratoire et bootstrap groupé.
- scripts/sobol_interaction_benchmark.py : effets principaux, totaux et interactions pures jusqu'à l'ordre 3.
- scripts/quantization_pairwise_design.py : plan factoriel 2×2 et différence de différences.

Règles :
1. Déclarer le nom, l'unité, le domaine et l'intervention de chaque facteur.
2. Une corrélation n'est pas une causalité.
3. Ne pas séparer les variantes d'un même modèle entre train et test.
4. Ne pas appliquer Sobol à des facteurs empiriques corrélés sans modèle adapté.
5. Corriger la multiplicité.
6. Valider hors échantillon et à budget identique.
7. Conserver les résultats négatifs.
8. Ne pas présenter les résultats synthétiques comme une validation LLM.

Priorités :
- P0 : MF01, MF02, MF03, MF07, MF10, MF11.
- P1 : MF04, MF05, MF06, MF08, MF09.
- P2 : MF12.
