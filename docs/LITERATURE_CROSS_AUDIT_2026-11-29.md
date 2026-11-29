# Audit croisé du dépôt test-math et de la littérature

**Date de l'audit :** 2026-11-29  
**Dépôt :** https://github.com/gat45/test-math  
**Branche examinée :** `main`  
**Commit de référence avant ajout :** `e52cc2d5b6f12dc92cf10216b382b6c98098ea06`  
**Périmètre :** inventaire Git (50 fichiers suivis), documentation scientifique, scripts NumPy, tests unitaires, workflow CI, rapport LoopedQwen existant et confrontation avec des sources primaires / littérature.

## 1. Résumé exécutif

Le dépôt possède déjà une architecture de recherche cohérente : contrats numériques partagés, génération de matrices contrôlées, métrologie spectrale, dynamique RNN, estimation de Lyapunov, sélection de modèles, tests d'interactions, quantification exploratoire et protocoles de réfutation.

Le rapport demandé, [`docs/LOOPEDQWEN_MATH_INTEGRATION.md`](LOOPEDQWEN_MATH_INTEGRATION.md), **était déjà présent** avant cet audit. Il contient Q09–Q14, les algorithmes et les tests proposés. Il est toutefois une spécification documentaire : les tests Q09–Q14 ne sont pas encore implémentés dans `scripts/` ou `tests/` du dépôt `test-math`. Son absence de lien dans le README est un défaut de navigation, pas une absence du fichier.

### Conclusions majeures

1. **Le socle RNN/spectral est mieux séparé qu'une simple formule de criticité.** Le code distingue rayon spectral, non-normalité, amplification transitoire, résolvante et exposants de Lyapunov. C'est conforme à la littérature sur les matrices non normales et les ESN.
2. **La variable H doit être nommée sans ambiguïté.** Le code calcule un indicateur normalisé fondé sur le commutateur (W^*W-WW^*). Ce n'est pas la même définition que la distance de Henrici issue de la partie triangulaire de Schur. Les documents doivent conserver cette définition exacte et éviter de laisser croire que toutes les variantes de « Henrici departure » sont interchangeables.
3. **Deux notions de rang coexistent et ne doivent pas être fusionnées.** Le code utilise le participation ratio des valeurs singulières au carré et le rang entropique calculé à partir des valeurs singulières normalisées. Ils répondent à des pondérations différentes.
4. **La résolvante sur un cercle discret est un diagnostic de grille.** Elle n'est ni le pseudospectre complet, ni le maximum continu de la résolvante, ni la constante de Kreiss.
5. **Le lien BBP est actuellement correctement isolé dans un banc GOE/Wigner à spike additif de rang un.** Il ne faut pas transposer ce seuil à Ginibre, aux matrices RNN génériques ou à la loi prédictive Ψ sans un modèle nul et un observable BBP définis.
6. **Les expériences ESN/NARMA-10 sont utiles mais ne suffisent pas à démontrer une propriété universelle.** Le choix de la variante NARMA, de la distribution d'entrée, du readout, du washout et du protocole d'évaluation doit être figé.
7. **Sobol est explicitement limité aux facteurs indépendants.** Les colonnes empiriques corrélées issues d'un modèle réel ne peuvent pas être passées directement à ce calcul en conservant l'interprétation classique des indices.
8. **La quantification PSI_Q est un banc synthétique de reconstruction/erreur fonctionnelle linéaire.** Elle ne valide ni un Transformer, ni une métrique de perplexité, ni l'allocation tensorielle d'un LLM.
9. **LoopCD : deux prépublications distinctes portent ce nom.** Le rapport doit continuer à pointer précisément le papier et la méthode visés, sans agréger les résultats de deux travaux différents.
10. **La priorité n'est pas d'ajouter davantage de scores.** Il faut d'abord consolider les définitions, les contrôles analytiques, la validation groupée, les intervalles d'incertitude et les expériences indépendantes.

## 2. Inventaire du dépôt et couverture de l'audit

L'arbre Git examiné comporte 50 fichiers suivis.

| Zone | Fichiers | Fonction |
|---|---:|---|
| Documentation racine | 2 | README, contexte de dépôt |
| Documentation scientifique `docs/` | 17 | hypothèses, audits, littérature, protocoles et rapports |
| Scripts `scripts/` | 16 | génération, mesures, modèles et campagnes synthétiques |
| Tests `tests/` | 13 | invariants mathématiques et contrats logiciels |
| CI | 1 | compilation, tests et smoke tests |
| Dépendances | 1 | exigences Python |

Fichiers de référence examinés :
- `README.md`, `docs/LOOPEDQWEN_MATH_INTEGRATION.md`
- `docs/RESEARCH_QUESTIONS_AND_INVESTIGATION_MATRIX_2026-11-29.md`
- `docs/FACTOR_IK_LITERATURE_REVIEW_2026-11-29.md`
- `docs/RNN_DMFT_BBP_AUDIT.md`
- `docs/EXTENDED_RNN_CODE_AUDIT_2026-11-29.md`
- `docs/CORRECTION_AUDIT_NUMERICAL_CONTRACTS_AND_NESTED_CV_2026-11-29.md`
- `docs/CONTROLLED_CRITICALITY_HYPOTHESES_2026-11-29.md`
- `docs/MULTIFACTOR_INTERACTION_INVESTIGATION_2026-11-29.md`
- `docs/ESN_NARMA10_FULL_LYAPUNOV_PROTOCOL.md`
- `docs/PSI_PREDICTIVE_MODEL_INTEGRATION_2026-11-29.md`
- `docs/PSI_QUANTIZATION_AUDIT_2026-11-29.md`
- `scripts/spectral_contract.py`, `scripts/spectral_framework.py`
- `scripts/rnn_hypothesis_tests.py`, `scripts/rnn_extended_audit.py`, `scripts/rnn_model_selection.py`
- `scripts/criticality_hypotheses.py`, `scripts/esn_narma10_benchmark.py`
- `scripts/rnn_jacobian_trace.py`, `scripts/ordered_jacobian_diagnostics.py`
- `scripts/bbp_wigner_diagnostics.py`
- `scripts/psi_model.py`, `scripts/psi_quantization_audit.py`, `scripts/psi_functional_quantization_audit.py`
- `scripts/factor_interaction_discovery.py`, `scripts/sobol_interaction_benchmark.py`, `scripts/quantization_pairwise_design.py`
- Les 13 fichiers de tests et `.github/workflows/rnn-validation.yml`.

Cette revue croise les contrats et les chemins principaux. Elle ne prétend pas remplacer une exécution complète des campagnes longues ni une reproduction indépendante de toutes les publications citées.

## 3. Croisement mathématique : définitions et littérature

### 3.1 Rayon spectral, stabilité locale et propriété d'écho

Pour la carte autonome :
[
x_{t+1}=\tanh(gWx_t)
]
le Jacobien à l'origine est (J(0)=gW). La condition locale de stabilité asymptotique de l'origine est donc (g\rho(W)<1), sous les conditions usuelles de linéarisation. Le seuil (g_{local}=1/\rho(W)) implémenté dans le dépôt est une identité locale.

Ce seuil n'est **pas** :
- une condition suffisante universelle de l'Echo State Property ;
- le seuil général de chaos non linéaire ;
- le signe de l'exposant de Lyapunov le long de toute trajectoire ;
- une mesure d'amplification transitoire.

Yildiz, Jaeger et Kiebel démontrent explicitement que le critère usuel ρ(W)<1 n'est pas suffisant pour l'ESP dans les ESN standard. Le rapport SCS (1988) traite un modèle de réseau aléatoire et une limite de grande dimension ; il éclaire le phénomène de chaos, mais ne prouve pas directement les seuils de la carte discrète tanh du dépôt.

**Décision :** conserver la séparation des seuils dans le README et les protocoles. Ne jamais présenter (g\rho=1) comme le seuil universel de chaos.

Sources :
- https://doi.org/10.1016/j.neunet.2012.07.005
- https://pubmed.ncbi.nlm.nih.gov/22885243/
- https://doi.org/10.1103/PhysRevLett.61.259
- https://harvest.aps.org/v2/journals/articles/10.1103/PhysRevLett.61.259/fulltext
- https://www.ai.rug.nl/minds/uploads/EchoStatesTechRep.pdf

### 3.2 H : indicateur de commutateur et départ de normalité de Henrici

Dans `scripts/spectral_contract.py`, le code calcule :
[
H_{comm}(W)=\frac{\|W^*W-WW^*\|_F}{\|W\|_F^2}
]
avec (H_{comm}(0)=0).

Cette quantité est :
- nulle pour les matrices normales ;
- sans dimension et invariante par multiplication scalaire non nulle ;
- fondée sur le commutateur avec l'adjoint conjugué.

Elle ne doit pas être confondue avec la mesure de Henrici classique issue de la décomposition de Schur :
[
\Delta_H(W)=\sqrt{\|W\|_F^2-\sum_i|\lambda_i(W)|^2}
]
(équivalente à la norme de la partie strictement triangulaire dans une décomposition de Schur).

Les deux quantités détectent la non-normalité, mais elles ne sont pas numériquement interchangeables. Les sources sur la non-normalité et les pseudospectres montrent aussi qu'un scalaire de départ à la normalité ne remplace pas l'analyse de la résolvante.

**Action recommandée :** garder le code inchangé dans cette revue, mais employer le nom explicite `H_comm` ou documenter partout la formule exacte. Ajouter un test comparatif qui calcule aussi `Delta_H` par Schur sur des matrices de contrôle et vérifie que les deux indicateurs ne sont pas accidentellement assimilés.

Sources :
- Henrici (1962), https://gdz.sub.uni-goettingen.de/download/pdf/PPN362160546_0004/PPN362160546_0004.pdf
- Trefethen (1997), https://people.maths.ox.ac.uk/trefethen/publication/PDF/1997_72.pdf
- Trefethen & Embree, https://press.princeton.edu/books/hardcover/9780691119465/spectra-and-pseudospectra
- Lee, https://doi.org/10.1137/S0895479893255184

### 3.3 Participation ratio et rang entropique

Le dépôt calcule deux mesures distinctes :

[
r_{PR}=\frac{(\sum_i\sigma_i^2)^2}{\sum_i\sigma_i^4}
]

[
r_{ent}=\exp\left(-\sum_i p_i\log p_i\right),
\qquad p_i=\frac{\sigma_i}{\sum_j\sigma_j}
]

Le premier est le participation ratio des **énergies singulières** (également apparenté au stable rank selon la normalisation usuelle). Le second est le rang entropique de Roy–Vetterli, basé sur les valeurs singulières normalisées par leur somme.

Ils peuvent donner des classements différents. Le code et les documents ont raison de les conserver séparément ; le nom générique `r_eff` doit toujours être accompagné de la formule réellement utilisée.

Sources :
- Roy & Vetterli (2007), référence et formule discutées dans https://doi.org/10.1109/ISIT.2007.4557309
- Tutoriel reservoir computing (2024), https://doi.org/10.1007/s11047-024-09997-y

### 3.4 Résolvante, pseudospectre et amplification transitoire

Le contrat numérique définit une résolvante sur le cercle (|z|=(1+\delta)\rho(W)), échantillonné sur un nombre fini d'angles, par :
[
\|(zI-W)^{-1}\|_2=1/\sigma_{min}(zI-W)
]

Le code expose peak, mean-log et log-peak. Il calcule aussi :
[
G_{max}(T;W)=\max_{0\leq k\leq T}\|W^k\|_2
]

Ces choix sont utiles pour comparer des matrices appariées, mais :
- un cercle ne balaie pas le plan complexe ;
- un échantillonnage angulaire fini peut manquer un pic étroit ;
- une moyenne ou un maximum sur ce cercle n'est pas la constante de Kreiss ;
- le diagnostic dépend de δ, du nombre de points et du rayon choisi.

La littérature de Trefethen établit précisément que le spectre seul peut être trompeur pour les matrices fortement non normales et que la résolvante/pseudospectre décrit mieux certains comportements. Le dépôt marque déjà le diagnostic de grille comme approximation : conserver cette réserve dans tous les résultats.

Sources :
- https://people.maths.ox.ac.uk/trefethen/publication/PDF/1997_72.pdf
- https://press.princeton.edu/books/hardcover/9780691119465/spectra-and-pseudospectra

### 3.5 Lyapunov : maximum et spectre complet

Le contrat `benettin()` calcule un exposant tangent maximal pour une carte tanh réelle. Le benchmark ESN/NARMA-10 calcule le spectre conditionnel complet par QR, le long d'une trajectoire pilotée.

Cette distinction est essentielle :
- le plus grand exposant ne décrit pas la distribution complète des directions instables ;
- les exposants d'un ESN piloté sont conditionnels à la séquence d'entrée ;
- ils ne sont pas automatiquement les exposants d'un réservoir autonome ;
- le nombre d'exposants positifs, leur somme et leur largeur sont des observables distinctes.

Benettin et al. (1980) fondent le calcul numérique des exposants multiples par orthogonalisation. Le QR à chaque pas dans la configuration de référence est un bon choix de départ. La robustesse doit néanmoins être vérifiée par durée, washout, tolérance de positivité et intervalles de QR.

Sources :
- https://doi.org/10.1007/BF02128236
- https://doi.org/10.1007/BF02128237

### 3.6 BBP : ne pas généraliser le banc Wigner

Le script `bbp_wigner_diagnostics.py` simule :
[
Y=G+\theta uu^T
]
avec (G) GOE normalisé, bord asymptotique du bulk à 2, seuil θ=1 et, au-dessus du seuil, valeur propre de sortie (θ+1/θ) et recouvrement théorique (1-θ^{-2}).

Le banc teste un modèle additif GOE/Wigner précis. Le papier BBP de 2005 concerne les matrices de covariance complexes ; Benaych-Georges & Nadakuditi généralisent des perturbations de rang fini sous des hypothèses déterminées. Le seuil Wigner ne doit donc pas être recyclé comme seuil universel pour Ginibre, matrices RNN, matrices non symétriques ou statistiques de quantification.

La loi Ψ du dépôt utilise des descripteurs de W et des cibles proxy (`resolvent_peak_grid`, `Gmax`). Elle n'est pas une loi BBP établie : le dépôt le documente correctement. Le point à maintenir est la définition préalable d'un vrai `BBP_obs`, de son modèle nul, du spike et de l'observable de détection.

Sources :
- BBP (2005), https://doi.org/10.1214/009117905000000233
- Benaych-Georges & Nadakuditi (2011), https://arxiv.org/abs/0910.2120
- https://doi.org/10.1016/j.aim.2011.02.007
- Modèle Wigner spiked et transition : https://proceedings.mlr.press/v267/lee25t.html

### 3.7 ESN / NARMA-10

La récurrence NARMA-10 codée utilise la forme :
[
y_{t+1}=0.3y_t+0.05y_t\sum_{i=0}^{9}y_{t-i}+1.5u_tu_{t-9}+0.1
]
avec (u_t\sim U(0,0.5)), et le code documente explicitement l'alignement (u[t]\mapsto y[t+1]).

Ce contrat correspond à une variante classique, mais la littérature utilise plusieurs paramètres, plages d'entrée et conventions d'initialisation. Un NMSE ne peut être comparé à un autre article sans aligner la variante exacte, le washout, les longueurs de séquences, la génération des entrées, la normalisation et le readout. Le tutoriel 2024 sur le reservoir computing avertit explicitement des problèmes de divergence et de multiplicité des variantes NARMA.

**Investigation :** conserver l'implémentation actuelle comme benchmark reproductible, ajouter un manifeste qui cite explicitement la variante, et inclure au moins une tâche de mémoire/capacité complémentaire pour ne pas faire porter toutes les conclusions sur NARMA-10.

Sources :
- Atiya & Parlos (2000), https://doi.org/10.1109/72.846741
- Jaeger, https://www.ai.rug.nl/minds/uploads/EchoStatesTechRep.pdf
- Yildiz et al. (2012), https://doi.org/10.1016/j.neunet.2012.07.005
- Tutorial (2024), https://doi.org/10.1007/s11047-024-09997-y

### 3.8 Interactions et indices de Sobol

Le script `sobol_interaction_benchmark.py` génère des entrées indépendantes uniformes et calcule les effets principaux, totaux et interactions jusqu'à l'ordre 3. Il annonce explicitement son hypothèse d'indépendance ; c'est correct.

Pour les facteurs mesurés dans un modèle réel (sensibilité de tenseurs, activation, routage, couche, précision), les variables peuvent être corrélées ou contraintes. Dans ce cas, les indices Sobol classiques n'ont plus l'interprétation habituelle sans modèle d'entrée adapté. Le plan factoriel 2×2 est un outil d'intervention plus directement interprétable, mais nécessite des évaluations appariées et un plan complet.

Sources :
- Sobol (2001), https://doi.org/10.1016/S0378-4754(00)00270-6
- Saltelli et al. (2010), https://doi.org/10.1016/j.cpc.2009.09.018
- SALib, https://github.com/SALib/SALib

### 3.9 Quantification : Gauge, rotations et Form-A U-1

Le rapport LoopedQwen décrit :
- G1 et G2 comme présents dans `build_loop_mixed_pack.py` ;
- G3 comme hypothèse non confirmée dans ce script ;
- un équilibrage par échelle RMS, avec compensation des poids/normes ;
- un contrôle MSE sur probes gaussiens ;
- une quantification Form-A U-1 avec rotation Hadamard par blocs et contraintes de syndrome.

Le croisement avec la littérature donne trois distinctions :

1. **Équilibrage par mise à l'échelle** : parenté mathématique avec les transformations équivalentes de SmoothQuant et AWQ, mais l'objectif, les statistiques et les garanties expérimentales doivent être comparés. AWQ utilise des statistiques d'activations pour identifier les canaux importants ; une RMS des poids seule n'est pas le même signal.
2. **Rotation Hadamard** : parenté avec QuIP/QuIP# et QuaRot, qui utilisent des rotations orthogonales pour réduire l'incohérence/outliers. QuIP# associe en plus RHT, arrondi adaptatif et codebook E8. Cela ne valide pas automatiquement le codebook A16/Barnes–Wall ou le syndrome proposé par Form-A U-1.
3. **Validation fonctionnelle** : l'orthogonalité et le round-trip prouvent les invariants algébriques, pas un gain de perplexité. Il faut une évaluation par tenseur, activations réelles, logits, KL, PPL et tâches aval.

Sources :
- AWQ, https://arxiv.org/abs/2306.00978
- GPTQ, https://arxiv.org/abs/2210.17323
- QuIP, https://arxiv.org/abs/2307.13304
- QuIP#, https://arxiv.org/abs/2402.04396
- QuIP# PMLR, https://proceedings.mlr.press/v235/tseng24a.html
- SmoothQuant, https://arxiv.org/abs/2211.10438
- QuaRot, https://arxiv.org/abs/2404.00456
- Dépôt LoopedQwen, https://github.com/jasontitus/loopedqwen

### 3.10 LoopCD : deux papiers différents

Le nom LoopCD désigne au moins deux travaux distincts identifiés dans la recherche :
- Liu et al., *Decoding Looped Transformers Better for (Almost) Free*, https://arxiv.org/abs/2610.02185 — contraste entre une passe récurrente finale et une passe antérieure, en logits ou hidden state.
- Yu, So & Park, *LoopCD: Loop-wise Contrastive Decoding for Improving Reasoning in Looped Language Models*, https://arxiv.org/abs/2609.24196 — méthode et analyse de stabilité des tokens dans LoopLM.

Le rapport du dépôt cite le premier. Il faut conserver cette référence précise pour les algorithmes correspondants. Ne pas importer les résultats de l'autre papier dans le même tableau sans comparaison formelle.

Sources d'indexation complémentaires :
- https://huggingface.co/papers/2610.02185
- https://huggingface.co/papers/2609.24196

## 4. Audit des familles de fichiers et couverture des tests

| Famille | Scripts principaux | Tests associés | État du croisement |
|---|---|---|---|
| Contrat spectral | `spectral_contract.py`, `spectral_framework.py` | `test_spectral_contract.py`, `test_spectral_framework.py` | Invariants normaux, complexes, rangs, résolvante et amplification couverts ; préciser H_comm vs Henrici-Schur |
| Criticité RNN | `criticality_hypotheses.py`, `rnn_hypothesis_tests.py` | `test_criticality_hypotheses.py` | Bons contrôles à spectre apparié ; seuil local à ne pas confondre avec chaos/ESP |
| Validation prédictive | `rnn_extended_audit.py`, `rnn_model_selection.py`, `psi_model.py` | `test_rnn_extended_audit.py`, `test_rnn_model_selection.py`, `test_psi_model.py` | Les tests valident le logiciel et les cas contrôlés, pas les scores historiques ni la généralisation |
| ESN / NARMA / Lyapunov | `esn_narma10_benchmark.py`, `rnn_jacobian_trace.py` | `test_esn_narma10_benchmark.py`, `test_rnn_jacobian_trace.py` | Contrôles QR et alignement présents ; campagne indépendante multi-dimensions à faire |
| Jacobiennes ordonnées | `ordered_jacobian_diagnostics.py` | `test_ordered_jacobian_diagnostics.py` | Ordre non commutatif testé ; compléter par trajectoires réelles et incertitude sur fenêtres |
| BBP | `bbp_wigner_diagnostics.py` | `test_bbp_wigner_diagnostics.py` | GOE additif de rang 1 seulement ; pas Ginibre |
| PSI quantification | `psi_quantization_audit.py`, `psi_functional_quantization_audit.py` | tests PSI associés | Synthétique ; ne valide pas les Transformers ni la qualité LLM |
| Interactions | `factor_interaction_discovery.py`, `sobol_interaction_benchmark.py`, `quantization_pairwise_design.py` | `test_factor_interaction_discovery.py` | Tests sur fonctions synthétiques ; indépendance Sobol et permutation à cadrer |
| CI | `.github/workflows/rnn-validation.yml` | découverte unittest | Smoke tests ; ne pas assimiler succès CI à validation scientifique |

### Points logiciels à garder sous surveillance

- La mesure `H` du contrat spectral est un commutateur normalisé ; l'étiquette historique « Henrici » peut induire une confusion avec la mesure Schur.
- Le diagnostic de résolvante est un maximum/moyenne sur une grille circulaire. Le pas angulaire, le rayon et δ font partie du résultat et doivent figurer dans le manifeste.
- L'estimation d'erreur standard par blocs du plus grand exposant suppose des blocs suffisamment longs pour réduire l'autocorrélation. Tester la stabilité à la taille et au nombre de blocs ; ne pas la présenter comme intervalle de confiance robuste sans cette vérification.
- Le test de sélection de modèle doit conserver les observations d'une même matrice dans un seul groupe, et toutes les étapes de prétraitement/choix d'hyperparamètres dans le fold d'entraînement. La documentation du dépôt identifie déjà nested CV comme exigence.
- Le script Sobol est valide pour ses entrées indépendantes simulées. Les données empiriques corrélées demandent un protocole différent.
- Les tests actuels sont majoritairement des tests d'invariants et de comportement. Ils ne constituent pas une réplication scientifique des valeurs annoncées dans les documents.

## 5. Rapport LoopedQwen : statut précis dans test-math

Le fichier existant :
https://github.com/gat45/test-math/blob/main/docs/LOOPEDQWEN_MATH_INTEGRATION.md

Il contient :
- Q09 Gauge Folding ;
- Q10 Retention Probe ;
- Q11 Mixed Precision Pack ;
- Q12 Form-A U-1 / Hadamard ;
- Q13 diagnostics latents et propagation d'erreur ;
- Q14 LoopCD ;
- une matrice de tests, une boucle G0–G10 et des sources complètes.

Statut vérifié dans l'arbre :
- **présent dans Git** ;
- **pas référencé dans la navigation du README** au commit de référence ;
- **aucun script Q09–Q14 dédié ni test unitaire Q09–Q14 n'apparaît dans l'arbre** ;
- le rapport est donc un plan d'intégration mathématique, pas une intégration exécutable achevée.

Le rapport garde les hypothèses, comme demandé. G3 reste non confirmé dans le fichier source précis. Les valeurs publiées par les auteurs de LoopedQwen restent des résultats rapportés, sans réplication indépendante dans ce dépôt.

## 6. Programme d'investigation priorisé

### P0 — définitions et contrôles analytiques

1. Ajouter un test de référence pour (H_{comm}), et calculer en parallèle (Δ_H) de Schur sur matrices normales, Jordan, triangulaires et matrices complexes.
2. Ajouter un cas de test de résolvante comparé à une recherche 2D plus dense sur petites matrices, afin de quantifier l'erreur de la grille circulaire.
3. Vérifier (|W^k|_2) par SVD exacte sur petites matrices et inclure (k=0) (déjà dans le contrat).
4. Tester le plus grand exposant contre une référence analytique sur matrices diagonales, puis mesurer l'effet de la taille des blocs sur l'erreur standard.
5. Vérifier l'algorithme BBP contre plusieurs tailles N et de nombreuses graines autour de θ=1 ; mesurer les fluctuations et l'overlap, pas seulement la moyenne.
6. Figer les définitions de PR, rang entropique, H_comm, Ψ, Φ, `BBP_obs` et leurs domaines dans un contrat unique.

### P1 — robustesse et généralisation

7. Nested CV groupée par `matrix_id`, LOFO et LODO avec hyperparamètres sélectionnés dans la boucle interne.
8. Bootstrap cluster par matrice, puis par famille lorsque le nombre de familles le permet ; rapporter tailles d'effet et intervalles.
9. Contrôle de multiplicité (maxT/FDR) pour les familles, métriques, gains et interactions testés.
10. Refaire NARMA-10 avec plusieurs seeds d'entrée, variantes documentées et au moins un benchmark mémoire complémentaire.
11. Comparer les prédicteurs Ψ/Φ à ρ seul, H_comm seul, PR seul, rang entropique, résolvante et Gmax.
12. Étudier les cas normaux (H_{comm}=0) sans pseudocount arbitraire ; garder les domaines de validité explicites.

### P2 — interactions et quantification

13. Comparer screening par paires, plan 2×2, Sobol et Shapley sur un simulateur dont les facteurs sont indépendants, puis sur données corrélées avec une méthode adaptée.
14. Évaluer les erreurs locales et conjointes : une somme des erreurs par tenseur ne remplace pas une mesure du modèle complet.
15. Pour Gauge Folding : vérifier invariance pré-quantification, round-trip, ablation G1/G2 et mesure sur activations réelles ; conserver G3 comme hypothèse.
16. Pour Form-A U-1 : vérifier orthogonalité, syndrome, packing/unpacking, injections de fautes, puis comparer à QuIP# / QuaRot à budget et backend identiques.
17. Pour LoopCD : ω=0 comme contrôle, balayage de ω, stabilité des normes, KL/PPL et qualité à coût/FLOPs égaux ; distinguer les deux papiers LoopCD.

### P3 — réplication indépendante

18. Répéter sur une seconde architecture ou un second générateur de matrices, une autre dimension et un environnement Python/NumPy indépendant.
19. Archiver pour chaque run : commit, seed, versions, configuration, corpus, manifestes, résultats bruts, stdout/stderr et hash des artefacts.
20. Distinguer dans chaque rapport : `SOURCE`, `HYPOTHÈSE`, `À TESTER`, `MESURÉ`, `RÉPLIQUÉ`.

## 7. Boucle de vérification scientifique obligatoire

- **V0 — Provenance :** commit, hash, version de code, dépendances, source primaire.
- **V1 — Reproduction :** reproduire le résultat ou l'algorithme source sans modification.
- **V2 — Invariants :** identités analytiques, cas limites, matrices de référence et tests de propriétés.
- **V3 — Référence indépendante :** seconde implémentation ou calcul exact sur petite dimension.
- **V4 — Numérique :** float64/float32, stabilité, conditionnement et erreurs d'arrondi.
- **V5 — Ablation :** isoler chaque facteur, y compris les interactions.
- **V6 — Validation :** splits groupés, nested CV, LOFO/LODO, bootstrap cluster et multiplicité.
- **V7 — Contre-exemples :** matrices normales, Jordan, nilpotentes, mal conditionnées, faible rang, complexes et cas limites.
- **V8 — Réplication :** environnement propre, seeds nouvelles, second jeu de données.
- **V9 — Décision :** ACCEPT / REVISE / REJECT par hypothèse ; ne jamais convertir un smoke test en preuve scientifique.

## 8. Références principales — URLs complètes

### RNN, DMFT, ESN et NARMA
- Sompolinsky, Crisanti & Sommers (1988), https://doi.org/10.1103/PhysRevLett.61.259
- Yildiz, Jaeger & Kiebel (2012), https://doi.org/10.1016/j.neunet.2012.07.005
- Jaeger, Echo State Network technical report, https://www.ai.rug.nl/minds/uploads/EchoStatesTechRep.pdf
- Atiya & Parlos (2000), https://doi.org/10.1109/72.846741
- Physical reservoir computing: a tutorial (2024), https://doi.org/10.1007/s11047-024-09997-y

### Non-normalité, résolvante et Lyapunov
- Henrici (1962), https://gdz.sub.uni-goettingen.de/download/pdf/PPN362160546_0004/PPN362160546_0004.pdf
- Trefethen (1997), https://people.maths.ox.ac.uk/trefethen/publication/PDF/1997_72.pdf
- Trefethen & Embree, https://press.princeton.edu/books/hardcover/9780691119465/spectra-and-pseudospectra
- Benettin et al. (1980), https://doi.org/10.1007/BF02128236
- Benettin et al. (1980), part 2, https://doi.org/10.1007/BF02128237

### BBP et matrices aléatoires
- Baik, Ben Arous & Péché (2005), https://doi.org/10.1214/009117905000000233
- Benaych-Georges & Nadakuditi (2011), https://arxiv.org/abs/0910.2120
- Lee & Lee (2025), https://proceedings.mlr.press/v267/lee25t.html

### Sensibilité et interactions
- Sobol (2001), https://doi.org/10.1016/S0378-4754(00)00270-6
- Saltelli et al. (2010), https://doi.org/10.1016/j.cpc.2009.09.018
- SALib, https://github.com/SALib/SALib

### Quantification
- GPTQ, https://arxiv.org/abs/2210.17323
- AWQ, https://arxiv.org/abs/2306.00978
- QuIP, https://arxiv.org/abs/2307.13304
- QuIP#, https://arxiv.org/abs/2402.04396
- QuIP# PMLR, https://proceedings.mlr.press/v235/tseng24a.html
- SmoothQuant, https://arxiv.org/abs/2211.10438
- QuaRot, https://arxiv.org/abs/2404.00456

### LoopedQwen / LoopCD
- LoopedQwen, https://github.com/jasontitus/loopedqwen
- LoopCD — Liu et al., https://arxiv.org/abs/2610.02185
- LoopCD — Yu et al., https://arxiv.org/abs/2609.24196
- Hugging Face Papers, https://huggingface.co/papers/2610.02185
- Hugging Face Papers, https://huggingface.co/papers/2609.24196

### Dépôts et ressources de référence
- Dépôt audité, https://github.com/gat45/test-math
- Geniex Quant Kit, https://github.com/gat45/geniex-quant-kit
- LoopedQwen, https://github.com/jasontitus/loopedqwen
- Hugging Face Papers, https://huggingface.co/papers
- ByHand.ai, https://www.byhand.ai/

**Note ByHand.ai :** ressource secondaire/éducative à consulter pour l'intuition et la présentation des concepts ; elle ne remplace pas un article primaire, une preuve ou une documentation de code reproductible.

## 9. Verdict de l'audit

**ACCEPT pour le socle expérimental comme banc de recherche exploratoire**, avec les réserves ci-dessus.  
**REVISE avant toute revendication scientifique forte** concernant Ψ, Φ, un seuil BBP appliqué aux RNN, une causalité de la non-normalité, une loi universelle de criticité ou un gain de quantification LLM.

Le dépôt est utile parce qu'il transforme plusieurs affirmations en hypothèses réfutables et tests reproductibles. La prochaine étape doit privilégier les contrats de définition et la validation hors échantillon plutôt que multiplier les métriques.

---
