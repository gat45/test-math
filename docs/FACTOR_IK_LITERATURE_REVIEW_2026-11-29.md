# Revue de littérature — croisements des indices i et k en quantification, spectre, Jacobiennes et MoE

- Date de revue : 2026-11-29
- Dépôt d'ancrage : https://github.com/gat45/test-math
- Branche : main
- Périmètre : littérature PTQ/MPQ, sensibilité des activations, dépendances inter-couches, perturbation spectrale, produits de Jacobiennes, routage MoE, allocation sous contraintes mémoire/latence.
- Méthode : revue séquentielle multi-sources (articles évalués, prépublications, documentation officielle, code).
- Statut : revue documentaire. Aucune nouvelle expérience scientifique n'est déclarée exécutée.
- Limite bibliométrique : les nombres de citations n'ont pas été vérifiés dans une base bibliométrique stable. Ils ne sont donc pas inventés ni utilisés pour classer les travaux.

## Table des matières

1. [Résumé exécutif](#1-résumé-exécutif)
2. [Notation : ce que i et k peuvent désigner](#2-notation--ce-que-i-et-k-peuvent-désigner)
3. [Quantification PTQ : groupes, canaux et erreurs](#3-quantification-ptq--groupes-canaux-et-erreurs)
4. [Sensibilité fonctionnelle et propagation inter-couches](#4-sensibilité-fonctionnelle-et-propagation-inter-couches)
5. [Spectre, perturbations et modes singuliers](#5-spectre-perturbations-et-modes-singuliers)
6. [Jacobiennes ordonnées et couplage des modes](#6-jacobiennes-ordonnées-et-couplage-des-modes)
7. [MoE : token, expert, routage et précision](#7-moe--token-expert-routage-et-précision)
8. [Croisements statistiques et optimisation](#8-croisements-statistiques-et-optimisation)
9. [Synthèse des conjectures](#9-synthèse-des-conjectures)
10. [Programme expérimental et boucles de vérification](#10-programme-expérimental-et-boucles-de-vérification)
11. [Risques, contrôles et critères d'arrêt](#11-risques-contrôles-et-critères-darrêt)
12. [Limites de la revue](#12-limites-de-la-revue)
13. [Références](#13-références)

## 1. Résumé exécutif

La littérature confirme que les deux lettres i et k peuvent représenter des indices de modes, de canaux, de colonnes, de groupes de quantification, de tokens, d'experts ou le nombre d'éléments retenus par un opérateur top-k. Elles ne désignent pas deux facteurs universels. Leur sens dépend de l'objet indexé et des dimensions de l'équation.

Trois conclusions structurent cette revue.

1. **La sensibilité locale n'est pas la sensibilité fonctionnelle.** AWQ, GPTQ et les travaux récents sur la sensibilité des activations montrent que l'importance dépend des activations, de la géométrie de l'erreur et, selon l'objectif, des gradients de la perte. [AWQ (2023); GPTQ (2022); Xu (2026)]
2. **La propagation inter-couches est déjà étudiée.** InfoQ et Schaefer et al. modélisent explicitement les dépendances en aval ou entre couches pour l'allocation de précision. Une contribution nouvelle ne peut donc pas être simplement « utiliser une sensibilité globale ». Elle doit démontrer un avantage mesurable de la décomposition JVP, de l'analyse par groupe ou du traitement des interactions croisées. [Schaefer et al. (2023); InfoQ (2025/2026)]
3. **Les MoE ajoutent une discontinuité de routage.** L'erreur de quantification peut modifier les scores, le classement des experts et le chemin de calcul. La fréquence d'utilisation d'un expert ne mesure pas à elle seule son importance fonctionnelle. [MoEQuant (2025); Replicate-and-Quantize (2026); VSRAQ (2026, prépublication)]

**Priorités recommandées :**
- P0 : définir un schéma de données sans ambiguïté pour les axes couche, tenseur, groupe, canal, mode, token, expert et précision.
- P0 : mesurer les termes croisés entre perturbations quantifiées propagées. Ne pas supposer que les erreurs s'additionnent.
- P1 : comparer le score propagé par JVP à AWQ/GPTQ, à une baseline Hessienne et à InfoQ.
- P1 : étudier l'interaction entre modes singuliers et groupes de quantification avec perturbation de premier ordre, puis vérifier les limites liées aux valeurs singulières répétées.
- P1 : sur MoE, séparer fréquence de routage, affinité token-expert, marge top-k, importance fonctionnelle et sensibilité à la quantification.
- P2 : relier ces scores à la latence et au placement matériel seulement après validation de la qualité.

## 2. Notation : ce que i et k peuvent désigner

### 2.1 Règle de lecture

Dans une expression \(A_{ik}\), i et k sont d'abord des indices. Ils ne sont pas automatiquement des variables explicatives ni des facteurs causaux.

Avant tout calcul, il faut déclarer :
- l'objet indexé ;
- le domaine de chaque indice ;
- l'ordre des axes ;
- les unités ;
- si l'indice représente une identité, un rang, une position ou un cardinal.

### 2.2 Inventaire des interprétations

| Domaine | i possible | k possible | Objet |
|---|---|---|---|
| Algèbre linéaire | ligne | colonne | élément \(A_{ik}\) |
| SVD | mode singulier gauche | mode singulier droit ou mode au temps suivant | couplage |
| Spectre | indice de valeur propre | rang spectral ou seuil | spectre |
| Rang faible | composante retenue | rang de troncature | approximation |
| Quantification | tenseur, couche ou canal | groupe, bloc ou colonne | erreur de quantification |
| MPQ | couche | choix de bit-width | allocation |
| Activations | feature/canal | token/position | sensibilité |
| Transformer | couche, tête ou neurone | couche, tête ou dimension | architecture |
| MoE | token | expert | routage |
| MoE top-k | token | cardinalité k | nombre d'experts sélectionnés |
| Jacobienne | mode au pas t | mode au pas t+1 | alignement |
| Statistiques | observation | variable ou classe | modèle de régression |
| Analyse factorielle | facteur latent | second facteur latent | interaction statistique |
| Optimisation | variable de décision | contrainte ou ressource | allocation |
| Matériel | unité de calcul | niveau mémoire/opération | placement |

### 2.3 Convention recommandée pour le projet

Ne pas réutiliser i et k avec plusieurs sens dans un même tableau. Préférer des noms sémantiques :

- \(\ell\) : couche ;
- \(n\) : tenseur/module ;
- \(g\) : groupe de quantification ;
- \(c\) : canal ou feature ;
- \(r\) : rang ou mode singulier ;
- \(t\) : token ou temps, selon le sous-système ;
- \(e\) : expert ;
- \(b\) : précision en bits ;
- \(q\) : choix de configuration.

Si un papier utilise i et k, conserver sa notation dans le résumé du papier, puis la mapper vers ce schéma interne.

## 3. Quantification PTQ : groupes, canaux et erreurs

### 3.1 AWQ : canaux pondérés par les activations

AWQ identifie des canaux saillants à partir de la distribution des activations. Il protège leur contribution par une transformation d'échelle équivalente, plutôt que de sélectionner uniquement les poids de grande amplitude. Le papier rapporte que la distribution des activations est un signal plus utile que la distribution des poids pour repérer les canaux importants. [AWQ (2023), arXiv]

\`\`\`
The activation distribution is more important than the weight distribution.
\`\`\`
[AWQ (2023), abstract]

**Lecture pour i,k :** i peut désigner un canal d'entrée ; k peut désigner un groupe de poids qui contient les colonnes associées. Ce croisement est une transposition expérimentale, pas une notation AWQ.

Source primaire : https://arxiv.org/abs/2306.00978

### 3.2 GPTQ : covariance et compensation d'erreur

GPTQ utilise une approximation de second ordre fondée sur la covariance des entrées et compense séquentiellement les erreurs de quantification. Dans les implémentations documentées, \`group_size\`, l'ordre des activations et le traitement séquentiel changent le comportement du quantificateur. [Frantar et al. (2022); Hugging Face Transformers documentation]

\`\`\`
GPTQ quantizes a model one layer at a time.
\`\`\`
[Hugging Face Transformers, GPTQ documentation]

La documentation Transformers précise notamment :
- taille de groupe par défaut souvent égale à 128 ;
- \`group_size=-1\` pour une granularité par colonne dans la configuration décrite ;
- \`desc_act\` pour l'ordre décroissant des activations ;
- quantification séquentielle pour utiliser les entrées déjà affectées par les couches précédemment quantifiées. [Hugging Face Transformers, documentation consultée le 2026-11-29]

**Lecture pour i,k :**
- i = colonne ou poids ;
- k = groupe de quantification ;
- variante : i = couche et k = précision candidate.

La correspondance entre un poids et son groupe doit rester explicite après permutation des colonnes. Un simple découpage par position peut être faux lorsque l'ordre des activations change.

Sources :
- https://arxiv.org/abs/2210.17323
- https://huggingface.co/docs/transformers/main/quantization/gptq
- https://huggingface.co/docs/transformers/main_classes/quantization

### 3.3 AWQ et GPTQ ne mesurent pas la même chose

AWQ s'appuie sur les statistiques d'activation et des transformations d'échelle. GPTQ utilise une structure de second ordre pour redistribuer l'erreur. Il ne faut donc pas comparer directement leurs scores sans harmoniser la cible, la calibration et le budget. [AWQ (2023); GPTQ (2022)]

La prépublication de Xu formalise une sensibilité liée aux activations pondérées par le gradient de la perte. Elle interprète AWQ et GPTQ comme des approximations obtenues sous des hypothèses différentes. Cette source est une prépublication arXiv, pas une validation indépendante de tous les résultats annoncés. [Xu (2026), arXiv]

Source : https://arxiv.org/abs/2601.11663

### 3.4 Quantification par groupe : documentation et implémentation

La documentation Hugging Face confirme que la taille des groupes, les axes de groupement, les modules exclus et les choix de backend font partie de la configuration réelle. Le code de GPTQModel documente aussi la correspondance des groupes après permutation des colonnes. [Hugging Face documentation; GPTQModel]

**Conséquence :** k peut être un indice de groupe, mais il faut aussi enregistrer l'axe de groupement et la permutation. Un indice de groupe n'a pas de sens sans cette métadonnée.

Sources :
- https://huggingface.co/docs/transformers/main_classes/quantization
- https://github.com/ModelCloud/GPTQModel/wiki/GPTQ
- https://github.com/IST-DASLab/gptq

## 4. Sensibilité fonctionnelle et propagation inter-couches

### 4.1 Dépendances inter-couches : elles existent déjà dans la littérature

Schaefer et al. proposent d'augmenter les informations Hessiennes par des dépendances inter-couches pour choisir les précisions. Leur travail montre que l'ordre de sensibilité calculé par une information Hessienne locale peut être insuffisant. Les expériences couvrent ResNet50, MobileNetV2 et BERT. [Schaefer et al. (2023), arXiv]

\`\`\`
Hessian estimation is typically insufficient in determining an effective ordering of layer sensitivities.
\`\`\`
[Schaefer et al. (2023), abstract]

Source : https://arxiv.org/abs/2306.04879

### 4.2 InfoQ : sensibilité globale par flux d'information

InfoQ mesure la variation d'information mutuelle dans les couches en aval après quantification d'une couche. Les scores servent ensuite à une allocation de bits sous contraintes, formulée comme un programme linéaire en nombres entiers. Le papier est publié à AAAI-26. Ses expériences rapportées portent sur MobileNetV2 et ResNet18 sur ImageNet. [Akbulut et al. (2025/2026), arXiv et AAAI-26]

\`\`\`
The quantization sensitivity of a layer should not be measured by its local properties.
\`\`\`
[InfoQ (2026), AAAI-26]

**Conséquence scientifique :** « mesurer l'effet global d'une quantification » n'est pas en soi une nouveauté. La piste à évaluer est la granularité par groupe, la propagation par JVP, la mesure explicite des interactions entre perturbations et le coût de calcul associé.

Sources :
- https://arxiv.org/abs/2508.04753
- https://ojs.aaai.org/index.php/AAAI/article/download/39039/43001
- https://github.com/mehmetemreakbulut/InfoQ

### 4.3 Sensibilité d'un canal et gradient de perte

Xu définit une sensibilité d'activation qui dépend des activations et du gradient de la perte. Dans son développement, la matrice de covariance des entrées est pondérée par l'importance des tokens selon le gradient de sortie. Le papier relie ce cadre à AWQ, GPTQ, Fisher diagonal et à des méthodes de reconstruction par blocs. [Xu (2026), arXiv]

\[
H_D=\frac{1}{n}X^\top D X,\qquad
D_{tt}=\|\nabla_{y_t}\mathcal L\|_2^2
\]

Cette formulation motive un contrôle important : une métrique fondée uniquement sur \(\|X_{:,j}\|\) peut ignorer le fait que certains tokens ont plus d'effet sur la perte que d'autres.

**Limite :** cette prépublication propose un cadre théorique et des expériences contrôlées. Elle ne démontre pas que l'estimateur JVP du projet est supérieur sur des Transformers réels.

Source : https://arxiv.org/abs/2601.11663

### 4.4 Relation avec l'estimateur propagé du projet

L'estimateur étudié dans le projet est :

\[
S_\ell(b)=\mathbb E\left[\left\|J_{\ell\rightarrow L}e_\ell(b)\right\|_2^2\right]
\]

Il estime l'effet en sortie d'une erreur de quantification \(e_\ell(b)\) à la couche \(\ell\).

Il faut comparer cette quantité à :
- une erreur de reconstruction locale ;
- une mesure activation-aware de type AWQ ;
- une mesure de second ordre de type GPTQ/Hessian ;
- une sensibilité à la perte de type gradient-weighted activation ;
- une mesure globale de type InfoQ.

Le protocole doit utiliser le même modèle, le même jeu de calibration, les mêmes perturbations et le même budget mémoire.

### 4.5 Les termes croisés : point scientifique prioritaire

Une approximation de premier ordre de l'erreur finale peut s'écrire :

\[
\delta y \simeq \sum_{a=1}^{m} z_a,\qquad
z_a=J_{a\rightarrow L}\,\delta h_a
\]

Alors :

\[
\|\delta y\|_2^2
=
\sum_a\|z_a\|_2^2+
2\sum_{a<c}\operatorname{Re}(z_a^*z_c)
\]

Le deuxième terme représente les interactions entre perturbations propagées. Il peut être positif ou négatif. La somme des sensibilités individuelles peut donc surestimer ou sous-estimer l'erreur combinée.

Définir :

\[
I_{ac}=2\mathbb E\left[\operatorname{Re}(z_a^*z_c)\right]
\]

et mesurer séparément :
- les contributions diagonales \(\mathbb E\|z_a\|^2\) ;
- les interactions \(I_{ac}\) ;
- le résidu entre l'approximation linéaire et le modèle quantifié réellement exécuté.

Cette équation fournit un fondement direct à l'étude couche × groupe, groupe × groupe et couche × couche. Elle ne garantit pas que le développement au premier ordre reste exact à 2 ou 3 bits.

## 5. Spectre, perturbations et modes singuliers

### 5.1 SVD et perturbation d'un mode

Pour une matrice :

\[
W=U\Sigma V^*
\]

et une perturbation \(E\), si une valeur singulière \(\sigma_i\) est simple et suffisamment séparée, sa variation au premier ordre est :

\[
\delta\sigma_i \simeq \operatorname{Re}(u_i^*Ev_i)
\]

Si l'erreur de quantification est décomposée par groupe :

\[
E=\sum_k E_k
\]

alors :

\[
\delta\sigma_i \simeq
\sum_k\operatorname{Re}(u_i^*E_kv_i)
\]

On peut donc définir un tableau mode × groupe :

\[
A_{ik}=\operatorname{Re}(u_i^*E_kv_i)
\]

et un score quadratique :

\[
Q_{ik}=|u_i^*E_kv_i|^2
\]

**Interprétation :** \(Q_{ik}\) estime la contribution de premier ordre du groupe k à la variation du mode singulier i. Ce n'est pas une mesure complète de la perte fonctionnelle du réseau.

### 5.2 Limites de cette projection

Cette projection ne suffit pas dans trois cas :

1. **Valeurs singulières répétées ou très proches.** Les vecteurs singuliers individuels ne sont pas stables. Il faut analyser des sous-espaces.
2. **Perturbation non petite.** INT2 ou INT3 peut sortir du régime où l'approximation de premier ordre est fiable.
3. **Effets hors diagonale.** Les termes \(u_i^*E_kv_j\), avec \(i\ne j\), peuvent modifier les directions et les modes, même si la projection diagonale est faible.

La stabilité des sous-espaces doit être contrôlée par des bornes de perturbation de type Wedin, et par des expériences où les valeurs singulières sont volontairement rapprochées.

Référence théorique :
- https://doi.org/10.1007/BF01932678

### 5.3 Conjecture mode × groupe

**H-SG1 :** les groupes de quantification ne contribuent pas uniformément aux modes singuliers dominants.

Expérience :
- calculer \(Q_{ik}\) par groupe ;
- comparer la somme des projections avec la variation singulière observée après quantification complète ;
- ajouter les termes hors diagonale ;
- comparer à des groupes permutés et à des perturbations aléatoires de même norme ;
- répéter pour plusieurs matrices, dimensions, familles de spectre et précisions.

Critère d'échec : aucune information prédictive supplémentaire par rapport à la norme de perturbation, à la sensibilité locale et à l'erreur de reconstruction.

## 6. Jacobiennes ordonnées et couplage des modes

### 6.1 Alignement des vecteurs singuliers dans les réseaux profonds

Haas et al. étudient les spectres des Jacobiennes profondes dans une vue à portes fixes. Ils montrent que la séparation spectrale peut entraîner un alignement des vecteurs singuliers dominants dans les produits de matrices. Le travail est publié dans les actes ICML 2026, PMLR 306. [Haas et al. (2026)]

\`\`\`
Sufficiently strong spectral separation forces singular-vector alignment.
\`\`\`
[Haas et al. (2026), abstract]

Source :
- https://proceedings.mlr.press/v306/haas26a.html
- https://arxiv.org/abs/2602.12384

### 6.2 Produit de deux Jacobiennes

Avec :

\[
J_t=U_t\Sigma_tV_t^*
\]

on obtient :

\[
J_{t+1}J_t
=
U_{t+1}\Sigma_{t+1}
\underbrace{V_{t+1}^*U_t}_{C_t}
\Sigma_tV_t^*
\]

et :

\[
C_{ik}(t)=v_{t+1,i}^*u_{t,k}
\]

Ici :
- i = mode singulier de sortie au temps t+1 ;
- k = mode singulier gauche au temps t.

Cette définition est dimensionnellement cohérente. Elle permet d'étudier les transferts entre modes successifs.

### 6.3 Ce que la littérature valide — et ne valide pas

La littérature sur l'alignement spectral rend l'étude de \(C_t\) pertinente. Elle ne valide pas automatiquement :
- la prédiction de la croissance par \(C_t\) ;
- l'utilisation de \(C_t\) comme score de quantification ;
- la transposition des résultats de réseaux à portes fixes vers toutes les RNN, Transformers ou MoE.

Il faut distinguer :
- alignement de vecteurs ;
- alignement de sous-espaces ;
- croissance du produit ordonné ;
- exposants de Lyapunov ;
- erreur fonctionnelle due à une quantification.

### 6.4 Conjecture modes successifs

**H-J1 :** les interactions multi-modes prédisent mieux la croissance des produits de Jacobiennes que le seul recouvrement du mode dominant.

Contrôles :
- rang tronqué 1, 2, 4, 8, puis complet ;
- permutation de l'ordre temporel ;
- permutation des modes ;
- matrices normales, non normales et Jordan ;
- contrôle des valeurs singulières proches ;
- comparaison avec \(h_L=L^{-1}\log\|J_{t+L-1}\cdots J_t\|_2\).

Le score scalaire \(R_t=|v_{t+1}^*u_t|^2\) ne doit pas remplacer la matrice complète \(C_t\).

## 7. MoE : token, expert, routage et précision

### 7.1 MoEQuant : calibration équilibrée et affinité token-expert

MoEQuant, publié à ICML 2025, identifie deux difficultés de quantification MoE :
- déséquilibre entre experts dans les données de calibration ;
- variation de l'affinité entre les exemples et les experts.

Il propose un échantillonnage équilibré des experts et une quantification guidée par l'affinité. Les auteurs rapportent un gain supérieur à dix points sur HumanEval pour DeepSeekMoE-16B en INT4, dans leurs conditions expérimentales. [Chen et al. (2025), PMLR]

\`\`\`
Affinity-Guided Quantization incorporates affinities between experts and samples.
\`\`\`
[MoEQuant (2025), abstract]

Source :
- https://proceedings.mlr.press/v267/chen25aa.html
- https://raw.githubusercontent.com/mlresearch/v267/main/assets/chen25aa/chen25aa.pdf

**Lecture pour i,k :** i = token ; k = expert. La matrice \(A_{ik}\) peut contenir un score d'affinité ou de routage. Ce n'est pas une mesure directe de l'importance fonctionnelle de l'expert.

### 7.2 VSRAQ : conserver la structure du routage

VSRAQ est une prépublication arXiv soumise le 4 juin 2026. Elle propose de préserver les valeurs des scores du routeur et leur structure : ordre des experts et marges aux frontières top-k. Elle souligne qu'une erreur numérique faible peut changer le chemin de calcul si le classement des experts change. [Park et al. (2026), arXiv]

\`\`\`
The top-k routing decision is determined not only by the numerical values of expert scores but also by their structural relationships.
\`\`\`
[VSRAQ (2026), Section 1]

Source : https://arxiv.org/abs/2606.05688

**Correction bibliographique :** la source primaire consultée est une prépublication arXiv. Ne pas la présenter comme un article ICML accepté sans preuve éditoriale supplémentaire.

Pour chaque token t, si les scores du routeur triés sont \(z_{t,(1)}\ge\cdots\), la marge de frontière peut être suivie par :

\[
m_t=z_{t,(k)}-z_{t,(k+1)}
\]

Une petite marge indique une sélection top-k fragile. Il faut mesurer le taux de changement des experts après quantification, en plus de l'erreur des logits du routeur.

### 7.3 Replicate-and-Quantize : fréquence et importance sont différentes

L'étude Replicate-and-Quantize rapporte que la fréquence de sélection ne reflète pas toujours l'importance d'un expert. Elle propose de répliquer des experts fortement sollicités et de quantifier des experts moins critiques sous un budget mémoire comparable. Le travail est une prépublication arXiv de 2026. [Liu et al. (2026), arXiv]

\`\`\`
Selection frequency does not reliably reflect expert importance.
\`\`\`
[Replicate-and-Quantize (2026), abstract]

Source : https://arxiv.org/abs/2602.19938

Il faut donc conserver des variables séparées :

\[
F_e=\text{fréquence de routage}
\]
\[
A_e=\text{affinité/calibration}
\]
\[
I_e=\text{importance fonctionnelle}
\]
\[
S_e(b)=\text{sensibilité à la quantification}
\]

Ne pas utiliser \(F_e\) comme substitut automatique de \(I_e\) ou \(S_e\).

### 7.4 Conjecture token × expert × précision

**H-M1 :** l'allocation de bits optimale pour un expert dépend de la distribution des tokens qui le sélectionnent, de la marge de routage et de sa sensibilité fonctionnelle.

Mesures minimales :
- nombre de tokens par expert ;
- distribution des probabilités de routage ;
- entropie de routage ;
- marge top-k ;
- changement de l'ensemble top-k après quantification ;
- erreur de sortie de chaque expert ;
- sensibilité propagée ;
- coût mémoire et latence.

Contrôle : calibration équilibrée par expert contre calibration naturelle. Un résultat doit être évalué sur un jeu de tokens distinct de celui qui a servi à la calibration.

## 8. Croisements statistiques et optimisation

### 8.1 Facteur × facteur : interaction statistique

Si i et k sont deux variables explicatives, on peut tester :

\[
Y=\beta_0+\beta_iX_i+\beta_kX_k+
\beta_{ik}X_iX_k+\epsilon
\]

\(\beta_{ik}\) mesure une interaction statistique dans le modèle choisi. Il ne démontre pas une causalité.

Le protocole doit inclure :
- variables centrées et échelles explicites ;
- interactions préenregistrées ;
- validation groupée par modèle, matrice ou couche ;
- intervalles de confiance ;
- contrôle de multiplicité si beaucoup d'interactions sont testées ;
- comparaison avec un modèle sans interaction.

### 8.2 Allocation sous budget

L'allocation de précision peut être formulée comme :

\[
\min_{q_{\ell,g}} \widehat{\mathcal L}(q)
\]

sous contraintes :

\[
\operatorname{RAM}(q)\le B_{\mathrm{RAM}},\qquad
\operatorname{latence}(q)\le B_{\mathrm{latence}}
\]

avec \(q_{\ell,g}\) le choix de précision pour le groupe g de la couche \(\ell\).

La fonction \(\widehat{\mathcal L}\) ne doit pas être supposée additive avant d'avoir mesuré les termes croisés. Si elle est additive par approximation, il faut publier l'erreur de cette approximation.

### 8.3 Coût matériel

Le format accepté par un planificateur n'assure pas l'existence d'un noyau efficace. La mesure doit inclure :
- taille effective du fichier et des poids résidents ;
- mémoire temporaire ;
- temps de déquantification ;
- TTFT et TPOT ;
- débit ;
- coût de calcul du score ;
- compatibilité réelle du backend.

Les contraintes matérielles sont une dimension d'optimisation, pas une propriété de la sensibilité mathématique.

## 9. Synthèse des conjectures

| ID | Croisement | Fondement documentaire | Nouveauté possible | Priorité |
|---|---|---|---|---|
| H-SG1 | mode singulier × groupe | perturbation SVD + quantification par groupe | attribution spectrale des erreurs par groupe | P1 |
| H-LG1 | couche × groupe | PTQ séquentielle et inter-couches | interactions de groupes propagées | P0 |
| H-LL1 | couche × couche | dépendances inter-couches, InfoQ | mesure explicite des termes croisés | P0 |
| H-J1 | mode t × mode t+1 | alignement des Jacobiennes | prédiction multi-modes de croissance | P1 |
| H-M1 | token × expert × bits | MoEQuant, VSRAQ, R&Q | allocation intégrant affinité, marge et sensibilité | P1 |
| H-C1 | canal × activation/gradient | AWQ et Xu | comparer JVP, gradient pondéré et covariance | P1 |
| H-B1 | bloc × précision | GPTQ et reconstruction par blocs | granularité optimale coût/qualité | P2 |
| H-H1 | score × coût matériel | MPQ et documentation backend | planification sous coût réel | P2 |

### 9.1 Classement

**P0 — à faire avant toute nouvelle formule :**
1. Contrat de notation et de données.
2. Mesure des termes croisés entre erreurs propagées.
3. Baselines AWQ/GPTQ/InfoQ et allocation uniforme à budget égal.

**P1 — hypothèses scientifiques :**
4. Projection mode × groupe avec contrôle des sous-espaces.
5. Couplage multi-modes des Jacobiennes.
6. Token × expert avec marge top-k et sensibilité.

**P2 — optimisation :**
7. Bloc × précision.
8. coût backend et placement mémoire.

## 10. Programme expérimental et boucles de vérification

### 10.1 Schéma de données minimal

\`\`\`json
{
  "model_id": "model/revision",
  "model_sha256": null,
  "layer_id": "layers.0",
  "tensor_name": "self_attn.q_proj.weight",
  "tensor_shape": [4096, 4096],
  "group_id": 0,
  "group_axis": 1,
  "group_size": 128,
  "bit_width": 4,
  "channel_id": null,
  "singular_mode_id": null,
  "token_id": null,
  "expert_id": null,
  "routing_margin": null,
  "local_weight_error": null,
  "activation_error": null,
  "propagated_error": null,
  "pairwise_interaction": null,
  "ppl_delta": null,
  "kl_logits": null,
  "ram_bytes": null,
  "latency_ms": null,
  "evidence_status": "NOT_MEASURED"
}
\`\`\`

Les valeurs non mesurées restent null. Ne pas remplir un champ par inférence.

### 10.2 Boucle A — définition et dimensions

1. Déclarer les axes et leurs unités.
2. Vérifier les dimensions de chaque matrice.
3. Vérifier les permutations de colonnes et le mapping des groupes.
4. Vérifier que les indices sont stables entre FP16 et quantifié.
5. Rejeter toute équation dont les dimensions ne sont pas cohérentes.

### 10.3 Boucle B — baseline

Comparer au minimum :
- FP16/BF16 ;
- quantification uniforme ;
- AWQ ;
- GPTQ ;
- score local ;
- score propagé JVP ;
- score propagé avec interactions croisées ;
- allocation mixte à budget mémoire égal.

### 10.4 Boucle C — contrôles négatifs

- permuter les groupes ;
- permuter les modes ;
- permuter les tokens ;
- mélanger les affectations expert-token ;
- comparer à une matrice aléatoire de même norme ;
- conserver des groupes de même taille et même distribution ;
- inclure matrices normales, non normales, faible rang, spectre lourd, spectre dégénéré et cas Jordan.

### 10.5 Boucle D — validation statistique

- au moins trois seeds ;
- calibration et validation séparées ;
- split par modèle ou architecture pour tester le transfert ;
- bootstrap par modèle/couche, pas seulement par token ;
- intervalles de confiance ;
- ablations ;
- correction de multiplicité ;
- publication des résultats négatifs.

### 10.6 Boucle E — validation fonctionnelle

Mesurer :
- perplexité ;
- KL des logits ;
- exactitude sur tâches ciblées ;
- stabilité du routage MoE ;
- RAM/VRAM ;
- TTFT ;
- TPOT ;
- débit ;
- coût du calcul des scores.

Le gain d'une métrique locale ne suffit pas. L'allocation doit battre les baselines à budget identique sur plusieurs domaines et au moins un second modèle.

## 11. Risques, contrôles et critères d'arrêt

| Risque | Contrôle obligatoire |
|---|---|
| Confondre indice et facteur | contrat de notation |
| Confondre rang k et indice k | type de variable explicite |
| Valeurs singulières répétées | analyse par sous-espace |
| Projection diagonale incomplète | termes hors diagonale |
| Approximation de premier ordre invalide à bas bits | comparaison avec quantification réelle |
| Corrélation token-expert biaisée | validation hors calibration |
| Fréquence expert assimilée à importance | mesurer \(F_e\), \(I_e\), \(S_e\) séparément |
| Score global déjà connu dans la littérature | comparer à InfoQ et inter-layer Hessian |
| Gain de qualité au prix d'une latence supérieure | Pareto RAM/latence/qualité |
| Recherche trop large et multiplicité | hypothèses préenregistrées |

**Critère d'arrêt :** si les scores mode × groupe, JVP ou interactions n'améliorent pas les baselines à budget égal, ne pas ajuster les seuils après observation. Conserver le résultat négatif et abandonner la conjecture dans le domaine testé.

## 12. Limites de la revue

1. Les citations bibliométriques n'ont pas été vérifiées de façon indépendante. Aucun nombre n'est fourni.
2. Les affiliations sont indiquées uniquement lorsqu'elles sont confirmées par la source primaire consultée. Elles ne sont pas extrapolées.
3. VSRAQ est traité comme une prépublication arXiv ; son statut de conférence n'est pas affirmé.
4. Les résultats rapportés dans les articles sont des résultats des auteurs. Ils ne sont pas reproduits ici.
5. Les travaux InfoQ et Schaefer et al. montrent que la sensibilité globale et les dépendances inter-couches existent déjà comme thèmes de recherche. La nouveauté potentielle doit être circonscrite à une méthode, une granularité ou une validation qui les dépasse.
6. La recherche sur ByHand.ai n'a pas identifié de publication technique primaire pertinente pour ces équations. Le site n'est pas utilisé comme preuve.
7. Les recherches GitHub dans les dépôts du projet n'ont pas retrouvé de définition textuelle commune des facteurs i et k. Cela ne prouve pas qu'aucune convention locale n'existe dans les scripts ou les données.

## 13. Références

### Articles évalués par les pairs

- [Chen et al., 2025] Zhixuan Chen et al. “MoEQuant: Enhancing Quantization for Mixture-of-Experts Large Language Models via Expert-Balanced Sampling and Affinity Guidance.” ICML 2025, PMLR 267, pp. 8245–8260. https://proceedings.mlr.press/v267/chen25aa.html
- [Haas et al., 2026] Nathanaël Haas, François Gatine, Augustin M. Cosse, Zied Bouraoui. “Why Deep Jacobian Spectra Separate: Depth-Induced Scaling and Singular-Vector Alignment.” ICML 2026, PMLR 306, pp. 39127–39155. https://proceedings.mlr.press/v306/haas26a.html
- [Akbulut et al., 2026] Mehmet Emre Akbulut, Hazem Hesham Yousef Shalby, Fabrizio Pittorino, Manuel Roveri. “InfoQ: Mixed-Precision Quantization via Global Information Flow.” AAAI-26, pp. 19598–19606. https://ojs.aaai.org/index.php/AAAI/article/download/39039/43001

### Prépublications et articles arXiv

- [Frantar et al., 2022] Elias Frantar, Saleh Ashkboos, Torsten Hoefler, Dan Alistarh. “GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers.” https://arxiv.org/abs/2210.17323
- [Lin et al., 2023] Ji Lin et al. “AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration.” https://arxiv.org/abs/2306.00978
- [Schaefer et al., 2023] Clemens J. S. Schaefer et al. “Augmenting Hessians with Inter-Layer Dependencies for Mixed-Precision Post-Training Quantization.” https://arxiv.org/abs/2306.04879
- [Xu, 2026] Bruce Changlong Xu. “Activation Sensitivity as a Unifying Principle for Post-Training Quantization.” v2, 20 October 2026. https://arxiv.org/abs/2601.11663
- [Park et al., 2026] Hancheol Park, Geonho Lee, Tairen Piao, Tae-Ho Kim. “Value-and-Structure Alignment for Routing-Consistent Quantization of Mixture-of-Experts Models.” Prépublication soumise le 4 June 2026. https://arxiv.org/abs/2606.05688
- [Liu et al., 2026] Zijie Liu et al. “A Replicate-and-Quantize Strategy for Plug-and-Play Load Balancing of Sparse Mixture-of-Experts LLMs.” https://arxiv.org/abs/2602.19938
- [Akbulut et al., 2025] Mehmet Emre Akbulut et al. “InfoQ: Mixed-Precision Quantization via Global Information Flow.” Version arXiv. https://arxiv.org/abs/2508.04753

### Documentation et code

- [Hugging Face, 2026] Transformers — GPTQ. https://huggingface.co/docs/transformers/main/quantization/gptq
- [Hugging Face, 2026] Transformers — Quantization configuration. https://huggingface.co/docs/transformers/main_classes/quantization
- [GPTQModel, 2026] Documentation de la correspondance des groupes et permutations. https://github.com/ModelCloud/GPTQModel/wiki/GPTQ
- [GPTQ, code] https://github.com/IST-DASLab/gptq
- [AWQ, code] https://github.com/mit-han-lab/llm-awq
- [InfoQ, code] https://github.com/mehmetemreakbulut/InfoQ

### Référence de perturbation spectrale

- [Wedin, 1972] Per-Åke Wedin. “Perturbation bounds in connection with singular value decomposition.” BIT Numerical Mathematics. https://doi.org/10.1007/BF01932678

---

## Registre de revue

- audit_mode: sequential-single-agent
- Checks completed:
  - primary-source search for AWQ, GPTQ, MoEQuant, VSRAQ, Replicate-and-Quantize, InfoQ, inter-layer Hessian dependencies, Jacobian singular-vector alignment;
  - cross-check of PMLR, AAAI, arXiv, Hugging Face documentation and GitHub code/documentation;
  - distinction between peer-reviewed proceedings, preprints, official docs and code;
  - mathematical dimension check for \(C_t=V_{t+1}^*U_t\);
  - first-order perturbation and pairwise interaction derivations;
  - explicit separation of established results, project-specific transpositions and conjectures.
- Checks not completed:
  - citation counts from a reliable bibliometric database;
  - independent reproduction of paper results;
  - full paper-by-paper code audit;
  - execution of new experiments on a real Transformer or MoE model.
- Decision: ACCEPT as a literature map and experimental design input. Do not treat the conjectures as validated scientific results.
