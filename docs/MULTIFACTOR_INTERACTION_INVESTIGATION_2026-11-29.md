# Investigation multi-facteurs : interactions, sensibilité globale et quantification

- Date : 2026-11-29
- Dépôt : https://github.com/gat45/test-math
- Méthode : revue séquentielle des articles primaires, dépôts de code et documentations officielles, puis conception et test de scripts NumPy.
- Statut : scripts exécutés localement sur données synthétiques. Aucun test sur un Transformer réel.
- Audit : sequential-single-agent.

## Table des matières

1. [Décision de recherche](#1-décision-de-recherche)
2. [Littérature : interactions déjà étudiées](#2-littérature--interactions-déjà-étudiées)
3. [Méthodes de découverte et limites](#3-méthodes-de-découverte-et-limites)
4. [Questions de recherche prioritaires](#4-questions-de-recherche-prioritaires)
5. [Scripts ajoutés](#5-scripts-ajoutés)
6. [Protocole d'exécution](#6-protocole-dexécution)
7. [Contrôles et critères de réfutation](#7-contrôles-et-critères-de-réfutation)
8. [Limites et statut des preuves](#8-limites-et-statut-des-preuves)
9. [Sources](#9-sources)

## 1. Décision de recherche

La recherche multi-facteurs est utile. Elle ne doit pas devenir une recherche aveugle de corrélations.

Il faut distinguer :
1. l'effet principal d'un facteur ;
2. l'effet conjoint de deux facteurs ;
3. les interactions d'ordre trois ou plus ;
4. le gain prédictif hors échantillon ;
5. le coût de calcul et le gain sous budget identique.

La littérature contient déjà des travaux qui mesurent les interactions entre couches. IMPQ utilise un jeu coopératif et des estimations Shapley. MixQuant étudie la dépendance de la distorsion d'une couche aux précisions des couches amont. InfoQ mesure un effet global en aval. Il ne faut donc pas présenter « mesurer les interactions entre couches » comme une idée nouvelle. [Zhao et al. (2025), arXiv, Abstract et §1; Misra et al. (2026), arXiv, Abstract; Akbulut et al. (2026), AAAI-26, Abstract]

~~~
We frame the mixed-precision quantization problem as a cooperative game among layers.
~~~
[IMPQ (2025/09), Abstract]

La contribution à tester est plus précise : granularité tenseur/groupe, interactions d'ordre supérieur, liens entre modes singuliers et groupes, propagation par Jacobiennes, routage MoE et coût de calcul du score. Ce sont des hypothèses de travail. Cette revue ne prouve pas qu'elles sont absentes de toute la littérature.

## 2. Littérature : interactions déjà étudiées

### 2.1 IMPQ : interactions entre couches par Shapley

IMPQ définit un jeu coopératif entre couches. Le papier propose SPQE pour estimer les contributions marginales et interactions par permutations Monte-Carlo. Le planificateur convertit ensuite les estimations en optimisation quadratique binaire avec des choix 2-bit ou 4-bit. Les expériences annoncées couvrent Llama-3, Gemma-2 et Qwen-3, avec Quanto, HQQ et GPTQ. [Zhao et al. (2025/09), arXiv, Abstract et §1]

~~~
we leverage Shapley value analysis to evaluate each layer’s expected marginal contribution under quantization-induced interactions.
~~~
[IMPQ (2025/09), §1]

**Conséquence :** comparer nos interactions explicites à une baseline de type Shapley/coalition. Les résultats d'IMPQ restent ceux des auteurs. La source primaire consultée est arXiv ; le statut éditorial doit être vérifié avant de le qualifier de publication évaluée par les pairs.
URL : https://arxiv.org/abs/2509.15455

### 2.2 MixQuant : la sensibilité dépend des couches amont

MixQuant indique que la distorsion d'une couche dépend de la précision appliquée aux couches amont. Il échantillonne des configurations amont quantifiées pour calculer des scores moyens, puis utilise un allocateur greedy pour différents budgets. Les auteurs rapportent des expériences avec Llama-3.2-3B, Llama-2-7B et Mistral-7B, avec AWQ et GPTQ. [Misra et al. (2026/07), arXiv, Abstract]

~~~
a layer's sensitivity depends strongly on the bitwidths of its upstream layers
~~~
[MixQuant (2026/07), Abstract]

**Conséquence :** mesurer les sensibilités sous plusieurs plans amont. Un classement mesuré uniquement dans un plan uniforme peut être instable. MixQuant est traité comme une prépublication arXiv ; ses résultats ne sont pas reproduits ici.
URL : https://arxiv.org/abs/2607.23047

### 2.3 InfoQ : sensibilité par flux d'information global

InfoQ mesure la variation d'information mutuelle dans les couches en aval après quantification d'une couche. Les scores sont utilisés dans un programme linéaire en nombres entiers sous budget. [Akbulut et al. (2026), AAAI-26, Abstract]

**Conséquence :** comparer les scores JVP et les interactions à InfoQ. Aucun score n'est supérieur sans test à budget égal.
URLs :
- https://arxiv.org/abs/2508.04753
- https://ojs.aaai.org/index.php/AAAI/article/download/39039/43001
- https://github.com/mehmetemreakbulut/InfoQ

### 2.4 Sobol : effets principaux et interactions d'ordre supérieur

L'analyse de Sobol décompose la variance de la sortie en effets principaux et interactions. Les indices d'ordre 2 décrivent les interactions entre paires. Les indices d'ordre total regroupent l'effet direct et les interactions avec les autres facteurs. La méthode classique suppose des entrées indépendantes. [Saltelli et al. (2010), Computer Physics Communications; SALib documentation]

~~~
the latter describing synthetically interactions among input factors.
~~~
[Saltelli et al. (2010), Abstract]

**Conséquence :** utiliser Sobol sur des plans contrôlés ou un simulateur où les facteurs sont indépendants. Ne pas appliquer les indices classiques directement à des colonnes empiriques corrélées.
URLs :
- https://doi.org/10.1016/j.cpc.2009.09.018
- https://github.com/SALib/SALib
- https://github.com/SALib/SALib/blob/main/src/SALib/analyze/sobol.py

### 2.5 Shapley interaction et Faith-Shap

Faith-Shap formalise des indices d'interaction Shapley avec des propriétés axiomatiques. Shapley-Taylor attribue des contributions à des interactions de sous-ensembles jusqu'à un ordre k. Ces méthodes ne sont pas interchangeables avec Sobol : leurs jeux de référence et hypothèses diffèrent. [Tsai et al. (2023), JMLR 24; Sundararajan et al. (2020), ICML/PMLR 119]

**Conséquence :** réserver Shapley aux expériences où la fonction de valeur d'une coalition est définie. Ne pas appeler « Shapley » une simple régression avec produit croisé.
URLs :
- https://www.jmlr.org/papers/volume24/22-0202/22-0202.pdf
- https://proceedings.mlr.press/v119/sundararajan20a.html

### 2.6 MoE : les interactions doivent inclure le routage

VSRAQ indique que de petites perturbations peuvent modifier le top-k d'experts et donc le chemin de calcul. Sa méthode vise à préserver les valeurs et la structure des scores du routeur. [Park et al. (2026/06), arXiv, Abstract et §1]

~~~
small quantization-induced perturbations can change the top-k expert selection
~~~
[VSRAQ (2026/06), Abstract]

**Conséquence :** mesurer la marge top-k, les changements de routage et la sensibilité de sortie. La fréquence d'activation ne suffit pas.
URL : https://arxiv.org/abs/2606.05688

### 2.7 GPTQ et granularité des groupes

La documentation Hugging Face expose les paramètres bits, group_size, desc_act, true_sequential et le groupement des modules quantifiés séquentiellement. Ces paramètres modifient la granularité et l'ordre du processus. [Hugging Face Transformers documentation, consultée le 2026-11-29]

**Conséquence :** stocker l'identité du groupe, son axe, sa taille, la permutation éventuelle et la précision.
URLs :
- https://huggingface.co/docs/transformers/main/quantization/gptq
- https://huggingface.co/docs/transformers/main_classes/quantization

### 2.8 ByHand.ai : ressource pédagogique

AI by Hand fournit des explications visuelles sur MXFP4, FP4, FP8, BitNet, MoE et les formats de quantification. La page MXFP4 consultée est une ressource pédagogique payante. Elle peut aider à vérifier l'intuition sur les formats, mais elle ne constitue pas une preuve de l'efficacité d'une méthode d'interaction. [Tom Yeh, AI by Hand, 2025/08]
URL : https://www.byhand.ai/p/mxfp4-fp4-fp8

## 3. Méthodes de découverte et limites

| Méthode | Mesure | Usage | Limite |
|---|---|---|---|
| Régression hiérarchique | effets principaux + produits par paires | screening tabulaire | association, dépendance aux covariables |
| Différence de différences 2×2 | effet conjoint sous interventions | couches/groupes | quatre évaluations par paire |
| Sobol S1/S2/ST | décomposition de variance | simulateur indépendant | indépendance des facteurs |
| Sobol ordre 3 | interaction pure de trois facteurs | petit nombre de facteurs | coût combinatoire |
| Shapley / Faith-Shap | contribution marginale de coalitions | plans complets | coût des coalitions |
| JVP / Jacobienne | propagation locale | sensibilité de sortie | approximation de premier ordre |
| Permutation | contrôle négatif | tester un signal non aléatoire | échangeabilité nécessaire |

### 3.1 Effet d'interaction contrôlé

Pour deux facteurs A et B à deux niveaux :

\[
I_{AB}=Y_{11}-Y_{10}-Y_{01}+Y_{00}
\]

Toujours préciser le sens de la métrique. Pour une perte où une valeur faible est meilleure, un signe positif peut signifier une interaction défavorable.

### 3.2 Décomposition de Sobol

\[
S_i=V_i/V(Y),\quad S_{ij}=V_{ij}/V(Y),\quad S_{T_i}=1-V_{\sim i}/V(Y)
\]

Un indice total élevé avec un indice principal faible peut signaler des interactions. Ces indices ne prouvent pas la causalité dans des données observationnelles corrélées.

### 3.3 Interaction par Jacobiennes

Pour des perturbations de couches propagées vers la sortie :

\[
z_a=J_{a\rightarrow L}\delta h_a
\]

\[
\|\sum_a z_a\|^2=\sum_a\|z_a\|^2+2\sum_{a<c}\operatorname{Re}(z_a^*z_c)
\]

Le terme croisé peut être positif ou négatif. La somme des scores locaux n'est donc pas nécessairement égale à l'erreur combinée.

### 3.4 Interaction mode × groupe

Pour \(W=U\Sigma V^*\), une valeur singulière simple et isolée vérifie au premier ordre :

\[
\delta\sigma_i\simeq\operatorname{Re}(u_i^*Ev_i)
\]

Si \(E=\sum_gE_g\), on peut calculer :

\[
A_{ig}=\operatorname{Re}(u_i^*E_gv_i)
\]

Cette projection ne capture pas tous les termes hors diagonale. Les sous-espaces remplacent les vecteurs individuels lorsque les valeurs singulières sont proches ou répétées.

## 4. Questions de recherche prioritaires

| ID | Question | Test | Priorité |
|---|---|---|---|
| MF01 | Les interactions entre groupes améliorent-elles le classement ? | plan 2×2 | P0 |
| MF02 | La sensibilité change-t-elle selon les précisions amont ? | échantillonnage de plans amont | P0 |
| MF03 | Les erreurs propagées s'additionnent-elles ? | plan individuel contre plan combiné | P0 |
| MF04 | Des interactions d'ordre 3 existent-elles ? | Sobol ordre 3 | P1 |
| MF05 | Les modes singuliers sont-ils associés à des groupes spécifiques ? | projection mode × groupe | P1 |
| MF06 | Les termes hors diagonale changent-ils la conclusion ? | projection complète | P1 |
| MF07 | Le score JVP améliore-t-il InfoQ, GPTQ et AWQ ? | comparaison à budget égal | P0 |
| MF08 | Shapley améliore-t-il le classement par rapport au plan 2×2 ? | coalitions | P1 |
| MF09 | Le changement de routage MoE explique-t-il une partie de la perte ? | marge top-k + stabilité | P1 |
| MF10 | Les interactions se transfèrent-elles à un deuxième modèle ? | validation hors modèle | P0 |
| MF11 | Les résultats survivent-ils à la correction de multiplicité ? | permutation maxT / FDR | P0 |
| MF12 | Le coût de mesure annule-t-il le gain ? | temps, RAM, TTFT, TPOT | P1 |

## 5. Scripts ajoutés

### 5.1 factor_interaction_discovery.py

- modèle principal avec effets principaux ;
- modèle hiérarchique avec produits par paires ;
- séparation train/test par groupe ;
- comparaison MSE hors échantillon ;
- score partiel par paire ;
- permutation de résidus avec ajustement maxT exploratoire ;
- bootstrap groupé pour l'intervalle de confiance global ;
- export JSON et CSV.

Exemples :

~~~bash
python scripts/factor_interaction_discovery.py --demo --out results/factor_interactions
python scripts/factor_interaction_discovery.py --input results/measurements.csv --target ppl_delta --factors rho,H,r_eff,S_l --group-col model_id --out results/factor_interactions
~~~

### 5.2 sobol_interaction_benchmark.py

- indices de premier ordre ;
- indices d'ordre total ;
- interactions pures jusqu'à l'ordre 3 par inversion de Möbius ;
- contrôles additif et variance nulle.

Exemples :

~~~bash
python scripts/sobol_interaction_benchmark.py --kind pair_triple --dimension 4 --max-order 3 --n 20000 --out results/sobol
python scripts/sobol_interaction_benchmark.py --kind additive --dimension 4 --max-order 3 --n 20000 --out results/sobol_additive
~~~

Le script est un banc de validation. Il n'est pas une analyse automatique de colonnes corrélées.

### 5.3 quantization_pairwise_design.py

Chaque paire génère quatre plans : baseline, A modifié, B modifié, A+B modifiés. Le runner externe doit évaluer le modèle et renseigner la colonne metric.

~~~bash
python scripts/quantization_pairwise_design.py design --units layer0,layer1,layer2 --baseline-bits 4 --altered-bits 2 --seeds 0,1,2 --out results/quant_pair_design.csv
python scripts/quantization_pairwise_design.py analyse --input results/quant_pair_design.csv --metric ppl_delta --out results/quant_pair_analysis.json
~~~

Le plan ne lance pas GPTQ, AWQ ou un backend GGUF. Il prépare les interventions et analyse leurs sorties.

### 5.4 Tests

Le nouveau fichier de tests vérifie huit cas : séparation par groupe, détection d'une interaction connue, corrélation indéfinie, interactions Sobol paires et triples, modèle additif, sortie de variance nulle, calcul exact 2×2 et rejet d'un plan incomplet.

## 6. Protocole d'exécution

### Étape 1 — banc synthétique

~~~bash
python -m py_compile scripts/factor_interaction_discovery.py scripts/sobol_interaction_benchmark.py scripts/quantization_pairwise_design.py
python -m unittest tests.test_factor_interaction_discovery -v
python scripts/factor_interaction_discovery.py --demo --out results/factor_interactions
python scripts/sobol_interaction_benchmark.py --kind pair_triple --n 20000 --out results/sobol
python scripts/quantization_pairwise_design.py design --units layer0,layer1,layer2 --out results/quant_pair_design.csv
~~~

### Étape 2 — données projet

Créer un CSV où chaque ligne correspond à une exécution indépendante. Ajouter :
- model_id, revision, seed, dataset_split ;
- layer_id, tensor_name, group_id, group_axis, group_size ;
- bits, backend, quantizer_version ;
- rho, H, r_eff, activation_score, S_l, local_error ;
- ppl_delta, kl_logits, task_score, ram_bytes, ttft_ms, tpot_ms.

Les valeurs non mesurées restent nulles ou absentes.

### Étape 3 — baselines

Comparer :
- précision uniforme ;
- imatrix ;
- AWQ ;
- GPTQ ;
- sensibilité locale ;
- sensibilité JVP ;
- InfoQ ;
- interactions 2×2 ;
- Shapley / SPQE si le coût d'évaluation est acceptable.

### Étape 4 — validation

- au moins trois seeds ;
- calibration et validation séparées ;
- séparation par modèle, famille ou matrice ;
- intervalles de confiance groupés ;
- correction de multiplicité ;
- deuxième modèle indépendant ;
- même budget mémoire et contraintes de latence ;
- rapport du coût de calcul du score.

## 7. Contrôles et critères de réfutation

| Risque | Contrôle |
|---|---|
| Corrélation prise pour causalité | intervention contrôlée 2×2 |
| Fuite entre variantes | split par groupe |
| Multiplicité des paires | permutation maxT, puis FDR |
| Dépendance des observations | bootstrap groupé et permutation adaptée |
| Sobol sur facteurs corrélés | plan indépendant ou méthode adaptée |
| Interaction due à l'échelle | centrage, normalisation et ablation |
| Ordre de quantification | randomisation de l'ordre |
| Effet de seed | mêmes seeds appariés |
| Score plus coûteux que le gain | mesurer temps, RAM et latence |
| Généralisation faible | validation sur un second modèle |

**Critère d'arrêt :** si les interactions n'améliorent pas les baselines hors échantillon, à budget égal, ne pas ajuster les seuils après observation. Conserver le résultat négatif.

## 8. Limites et statut des preuves

- Les scripts ont été exécutés sur des fonctions synthétiques.
- Huit tests unitaires locaux ont réussi.
- Les scripts utilisent NumPy seulement.
- La permutation des résidus est exploratoire. Les lignes dépendantes nécessitent une permutation adaptée.
- Sobol suppose des facteurs indépendants.
- Le plan 2×2 ne pilote aucun quantificateur.
- Aucune validation Transformer, LLM, MoE, GGUF, CUDA ou XDNA n'a été effectuée.
- Les résultats d'IMPQ, MixQuant, InfoQ et VSRAQ sont les résultats rapportés par leurs auteurs.
- Aucun nombre de citations bibliométriques n'est fourni.
- ByHand.ai apporte une explication visuelle des formats, pas une preuve scientifique d'une méthode d'interaction.

## 9. Sources

### Articles et prépublications

- [Zhao et al., 2025/09] Junchen Zhao et al. “IMPQ: Interaction-Aware Layerwise Mixed Precision Quantization for LLMs.” arXiv:2509.15455. https://arxiv.org/abs/2509.15455
- [Misra et al., 2026/07] Ashitabh Misra, Madhav Agrawal, Arham Jain, Tarek Abdelzaher. “MixQuant: Adaptive Mixed-Precision Quantization for Large Language Models.” arXiv:2607.23047. https://arxiv.org/abs/2607.23047
- [Akbulut et al., 2026] Mehmet Emre Akbulut et al. “InfoQ: Mixed-Precision Quantization via Global Information Flow.” AAAI-26. https://ojs.aaai.org/index.php/AAAI/article/download/39039/43001
- [Saltelli et al., 2010/02] Andrea Saltelli et al. “Variance based sensitivity analysis of model output. Design and estimator for the total sensitivity index.” Computer Physics Communications 181(2), 259–270. https://doi.org/10.1016/j.cpc.2009.09.018
- [Tsai et al., 2023/03] Che-Ping Tsai, Chih-Kuan Yeh, Pradeep Ravikumar. “Faith-Shap: The Faithful Shapley Interaction Index.” JMLR 24, 1–42. https://www.jmlr.org/papers/volume24/22-0202/22-0202.pdf
- [Sundararajan et al., 2020] Mukund Sundararajan, Kedar Dhamdhere, Ashish Agarwal. “The Shapley Taylor Interaction Index.” ICML 2020, PMLR 119. https://proceedings.mlr.press/v119/sundararajan20a.html
- [Park et al., 2026/06] Hancheol Park et al. “Value-and-Structure Alignment for Routing-Consistent Quantization of Mixture-of-Experts Models.” arXiv:2606.05688. https://arxiv.org/abs/2606.05688

### Code et documentation

- [SALib repository] https://github.com/SALib/SALib
- [SALib Sobol implementation] https://github.com/SALib/SALib/blob/main/src/SALib/analyze/sobol.py
- [Hugging Face GPTQ documentation] https://huggingface.co/docs/transformers/main/quantization/gptq
- [Hugging Face quantization configuration] https://huggingface.co/docs/transformers/main_classes/quantization
- [InfoQ code] https://github.com/mehmetemreakbulut/InfoQ
- [AI by Hand MXFP4/FP4/FP8] https://www.byhand.ai/p/mxfp4-fp4-fp8

---

## Registre d'audit

- audit_mode: sequential-single-agent
- Checks completed: littérature arXiv/PMLR/JMLR/AAAI; documentation Hugging Face; GitHub SALib; page ByHand.ai; scripts compilés; huit tests unitaires; smoke runs synthétiques; CI du commit 1631bda : compilation, tests unitaires et smoke tests multi-facteurs réussis.
- CI complète : échec identifié dans l'ancien script psi_functional_quantization_audit.py (import du module scripts depuis une exécution directe). Correctif d'import relatif/fallback ajouté dans le commit suivant.
- Checks not completed: reproduction LLM/MoE; CI complète après correctif; comptage de citations; audit exhaustif de toutes les publications.
- Decision: ACCEPT comme cadre de recherche et banc de test. Ne pas déclarer une validation scientifique sur modèles réels.


## 10.7 Revue corrective du 29 novembre 2026

Les contrôles de code ont identifié puis corrigé les points suivants :
- les permutations de résidus du screening sont maintenant restreintes à chaque groupe lorsque `--group-col` est fourni ;
- le schéma de permutation utilisé est écrit dans le JSON ;
- les paramètres de validation du screening et les dimensions des groupes sont contrôlés ;
- les entrées et sorties du modèle Sobol sont contrôlées (dimensions, taille d'échantillon et valeurs finies) ;
- les plans factoriels rejettent les seeds vides ou dupliquées, les niveaux invalides et les largeurs de bits incohérentes ;
- un intervalle bootstrap n'est plus présenté comme estimé lorsqu'il n'existe qu'une seule répétition ;
- des tests de non-régression couvrent ces cas ;
- la commande ciblée du README utilise `unittest discover`, sans dépendre de l'import implicite du dossier `tests`.

**Statut d'exécution de cette revue corrective :** les modifications sont poussées sur `main`. L'environnement d'exécution local de cette session ne peut pas résoudre `github.com`. Le connecteur GitHub ne fournit pas de déclenchement manuel de workflow ni de résultat de run pour les commits push. Les tests de cette correction sont donc **préparés mais non exécutés dans cette session**. Ne pas annoncer PASS avant un run CI observé.

**Limites restantes :**
- les permutations intra-groupe supposent l'échangeabilité des résidus au sein de chaque groupe ; elles ne sont pas adaptées automatiquement aux séries temporelles ou aux groupes avec structure interne ;
- le screening maxT est exploratoire et ne remplace pas un protocole d'inférence préenregistré ;
- les tests synthétiques ne valident pas la méthode sur un Transformer réel ;
- les indices Sobol classiques supposent des facteurs indépendants ;
- le plan 2×2 génère un protocole et analyse des mesures fournies ; il ne lance pas un quantificateur.


## 10.8 Exécution locale ciblée — 29 novembre 2026

**Résultat observé dans l'environnement Python de validation de cette session.** Les quatre fichiers Python testés ont été récupérés depuis la branche `main` via GitHub, puis exécutés localement. Le dépôt complet n'a pas pu être cloné car la résolution DNS de `github.com` a échoué. Il s'agit donc d'une reproduction ciblée des fichiers concernés, pas d'un checkout Git complet.

### Tests unitaires ciblés

Commande :
```bash
python -m unittest discover -s tests -p test_factor_interaction_discovery.py -v
```

Résultat : **14 tests PASS, 0 FAIL, 0 ERROR** ; durée 0,214 s.

### Compilation

`py_compile` : **3 scripts PASS** :
- `scripts/factor_interaction_discovery.py`
- `scripts/sobol_interaction_benchmark.py`
- `scripts/quantization_pairwise_design.py`

### Smoke tests CLI

- Screening factoriel en mode demo : **PASS**.
  - 1 200 lignes ; 900 train ; 300 test ; 60 groupes.
  - MSE effets principaux : 0,821116.
  - MSE tous les termes pairwise : 0,170232.
  - Gain MSE : 0,650884 ; bootstrap 95 % [0,529900 ; 0,790038].
  - Schéma de permutation annoncé : résidus permutés à l'intérieur des groupes d'entraînement.
  - La paire synthétique `x0 × x1` arrive première ; p maxT = 0,01 avec 99 permutations.
- Sobol avec interactions paire + triple : **PASS**.
  - Interaction pure `(x0,x1)` : 0,58436.
  - Interaction pure `(x1,x2,x3)` : 0,09040.
- Sobol sur modèle additif : **PASS**.
  - Interaction absolue maximale : 2,22e-16.
- Génération d'un plan 2×2 pour trois unités et trois seeds : **PASS**.
  - 36 lignes générées.
- Analyse CLI du plan rempli par une métrique synthétique : **PASS**.
  - Trois paires analysées ; interaction récupérée : 5,0 pour chacune.

### Portée et limites

Ces résultats valident les tests unitaires ciblés et les chemins CLI sur données synthétiques. Ils ne valident pas :
- l'ensemble des tests du dépôt ;
- le workflow GitHub Actions ;
- la validité statistique des permutations pour des données temporelles ou dépendantes ;
- la performance sur des poids ou activations d'un Transformer réel.

Le clonage complet a échoué par indisponibilité DNS. Aucun statut CI n'a été retourné par les contrôles GitHub disponibles. **CI : NON VÉRIFIÉE.** **Tests complets du dépôt : NON EXÉCUTÉS.**