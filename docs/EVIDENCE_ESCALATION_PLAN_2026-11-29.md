# Evidence escalation plan — 2026-11-29

**Scope:** évaluer si les métriques spectrales et géométriques observées sur les ESN apportent une information prédictive robuste, puis déterminer si cette information peut être transférée à des tâches et architectures externes.

**Statut du document :** protocole proposé à partir des résultats disponibles au 2026-11-29. Les résultats déjà obtenus sont séparés des seuils de décision futurs. Aucun résultat futur n'est présumé.

> **Convention de comptage.** La demande mentionne « cinq niveaux (N0 → N5) ». N0, N1, N2, N3, N4 et N5 font six niveaux. Le présent plan conserve les six jalons pour ne pas fusionner deux niveaux de preuve distincts.

---

## 1. État des preuves au départ

### 1.1 Résultats déjà observés

| Analyse | Résultat | Lecture |
|---|---:|---|
| Panel principal | \(\rho(\lambda, \log NMSE)=+0,799\) | Association forte dans la recette initiale |
| Hors-recette brut | \(\rho=-0,064\) ; IC \([-0,19;+0,07]\) | Pas de transfert brut |
| Hors-recette apparié en NMSE | \(\rho=+0,328\) ; IC \([+0,201;+0,446]\) | Signal positif, mais inférieur au seuil de robustesse |
| AUC hors-recette apparié | 0,658 | Sous le seuil opérationnel de 0,75 |
| Canal mémoire hors-recette apparié | \(\rho(\lambda,MC)=-0,065\) ; IC \([-0,195;+0,068]\) | Canal mémoire non confirmé |
| Dérive de l'état moyen | Canal propre +0,318 ; chute du canal λ = 0,169 | Canal secondaire |
| Conditionnement Gram | Canal propre −0,310 ; chute du canal λ = 0,383 | Meilleur porteur mesuré, mais signe contraire à l'hypothèse |
| Rang / conditionnement Gram | Spearman = −0,943 | Forte colinéarité ; ne pas compter comme deux mécanismes indépendants |
| Résiduel de λ après contrôle des mécanismes | 0,416 | Part non expliquée |
| PSI_Q sur données synthétiques | Corrélations −0,1930 / −0,2075 / +0,2610 / +0,99648 | PSI_Q est presque redondant avec Z dans ce panel |

### 1.2 Conséquence pour le plan

- La relation \(\lambda\)–performance n'est pas réfutée dans tous les régimes : elle réapparaît après appariement NMSE.
- Sa force dépend du régime expérimental. Le résultat apparié (+0,328) reste inférieur au seuil de transfert retenu (+0,40).
- Le canal mémoire ne réapparaît pas après appariement.
- Le conditionnement Gram et le rang décrivent probablement un même canal géométrique dans les données présentes.
- Aucun des six mécanismes étudiés n'atteint simultanément les critères de dominance : chute du canal \(\lambda\) ≥ 0,30 et résiduel < 0,30.
- Les chiffres FID non vérifiables ne sont pas utilisés comme preuves dans ce protocole.

---

## 2. Échelle de preuve : N0 à N5

Chaque niveau est un jalon. Un niveau supérieur ne peut être déclaré que si les critères du niveau précédent sont satisfaits ou si l'écart est explicitement documenté.

| Niveau | Signification | Exigence minimale | Ce que le niveau ne prouve pas |
|---|---|---|---|
| **N0 — Corrélation observée** | Association calculée sur un panel donné | Statistique, taille d'échantillon, intervalle de confiance, recette et code identifiés | Ni causalité, ni robustesse, ni généralisation |
| **N1 — Réplication de recette** | Résultat reproduit avec la recette et une implémentation indépendante | Même signe et amplitude compatible dans deux chemins de calcul | Pas de généralisation hors recette |
| **N2 — Fiabilité des mesures** | Résultat stable entre histoires, tirages et répétitions | ICC, consistance inter-histoires et correction d'atténuation documentés | Pas de causalité |
| **N3 — Intervention causale** | Une variable est manipulée en maintenant les autres facteurs pertinents constants | Intervention préenregistrée, pente intra-matrice, contrôles et IC | Pas de validité externe |
| **N4 — Validation externe** | Transfert à des tâches et familles non utilisées pour construire l'hypothèse | Résultats sur tâches synthétiques distinctes et familles réelles | Pas encore de réplication indépendante par un tiers |
| **N5 — Validation externe indépendante** | Réplication par une autre équipe ou un environnement indépendant | Protocole gelé, données/modèles indépendants, graines non communiquées à l'avance, résultats reproductibles | Ne prouve pas une loi universelle au-delà du domaine testé |

**Règle de langage :** employer « observé » pour N0, « répliqué » pour N1, « fiable » pour N2, « effet causal compatible avec le protocole » pour N3, « validé sur les tâches/familles testées » pour N4 et « répliqué indépendamment » pour N5. Ne pas employer « loi générale » sur la seule base de N0–N4.

---

## 3. Règles statistiques communes

1. **Unité d'analyse :** préciser si chaque observation est une matrice, une histoire, une trajectoire, une tâche ou une famille. Ne pas traiter des répétitions d'une même matrice comme des observations indépendantes.
2. **Intervalles :** rapporter les estimations avec IC à 95 %. Pour les corrélations, utiliser une méthode adaptée à la dépendance des observations et documenter le bootstrap ou la permutation.
3. **Multiplicité :** correction de Holm par axe pour les hypothèses confirmatoires. Les analyses exploratoires sont étiquetées comme telles.
4. **Graines :** les plages proposées ci-dessous sont réservées par axe. Une graine ne doit pas être réutilisée pour régler puis évaluer un même modèle, sauf si cette séparation est explicitement prévue.
5. **Appariement NMSE :** rapporter la médiane, la distribution complète et les queues extrêmes. L'appariement des médianes de fenêtres ne suffit pas à démontrer l'équivalence des distributions.
6. **Reproductibilité :** consigner commande, version du code, paramètres, graines, durée, code de sortie et artefacts JSON dans `docs/evidence/2026-11-29/` ou un sous-répertoire daté dédié.
7. **Pas de sélection a posteriori :** ne pas modifier seuils, tâches, strates ou exclusions après inspection des résultats confirmatoires. Toute déviation crée une analyse exploratoire distincte.

---

## 4. Axes expérimentaux

Les coûts sont des estimations de calcul pour les expériences décrites, hors temps d'analyse et de rédaction. Ils doivent être remplacés par les durées mesurées dans le journal d'exécution.

### A1 — Réplication de recette et indépendance du chemin de calcul

**Hypothèse A1-H1.** Dans le régime de la recette initiale, l'association entre \(\lambda\) et la performance ESN est reproductible quand l'échantillonnage est stratifié sur \(\lambda\) et que les métriques sont calculées par un second chemin numérique indépendant.

**Hypothèse A1-H2.** Le résultat ne dépend pas d'une seule implémentation de la norme ou du générateur pseudo-aléatoire.

**Design**
- Échantillonnage stratifié en cinq strates de \(\lambda\), avec effectifs équilibrés.
- Deux chemins de calcul : chemin historique et chemin indépendant utilisant la norme 2 et PCG64DXSM.
- Ajouter une entrée AR(1) pour vérifier que le signal ne dépend pas d'une seule structure d'entrée.
- Geler les matrices et paramètres avant le calcul des métriques.
- Comparer \(\rho(\lambda,\log NMSE)\), \(\rho(\lambda,MC)\) et l'AUC de classification de la moitié la plus dégradée.

**Seuils confirmatoires proposés**
- Performance : \(\rho(\lambda,\log NMSE)\ge +0,40\), avec IC à 95 % excluant zéro.
- Canal mémoire : \(\rho(\lambda,MC)\le -0,40\), avec IC à 95 % excluant zéro.
- Discrimination : AUC ≥ 0,75.
- Robustesse numérique : même signe dans les deux chemins ; différence absolue entre estimations de corrélation ≤ 0,10.

Ces seuils sont des seuils de décision du protocole, pas des résultats déjà acquis.

**Graines proposées :** 7500–7519. Utiliser des sous-graines dérivées et enregistrées pour les matrices, l'entrée AR(1) et les permutations.

**Coût estimé :** environ 1 minute.

**Critère d'arrêt**
- Arrêter la revendication de réplication si les deux chemins échouent aux seuils confirmatoires.
- Si un seul chemin passe, classer le résultat comme dépendant de l'implémentation et ouvrir une investigation numérique ; ne pas déclarer A1 réussi.
- Si le canal performance passe mais pas le canal mémoire, valider uniquement le canal performance.

**Niveau visé :** N1.

### A2 — Dix histoires et fiabilité de la mesure

**Hypothèse A2-H1.** L'ordre des performances et des métriques entre matrices reste suffisamment stable lorsque chaque matrice est évaluée sur dix histoires indépendantes.

**Hypothèse A2-H2.** La correction d'atténuation ne transforme pas une mesure instable en preuve de prédiction robuste ; la fiabilité doit être mesurée avant d'interpréter les corrélations corrigées.

**Design**
- Dix histoires/tirages indépendants par matrice.
- Calculer les 45 paires de consistance par matrice ou unité expérimentale, sans les traiter comme 45 observations indépendantes.
- Estimer ICC avec définition du modèle (ICC(1), ICC(2) ou ICC(3)), unité et intervalle de confiance explicités.
- Estimer la corrélation brute et la corrélation corrigée pour l'atténuation.
- Rapporter les distributions par histoire, la variance intra-matrice et la variance inter-matrices.
- Distinguer la fiabilité de NMSE de la fiabilité de MC et de \(\lambda\).

**Seuils confirmatoires proposés**
- Fiabilité minimale : ICC ≥ 0,75, avec borne inférieure de l'IC à 95 % ≥ 0,60.
- Fiabilité forte : ICC ≥ 0,90.
- Corrélation corrigée : rapporter l'estimation et son IC ; une valeur > 0,90 ne suffit pas à elle seule si la fiabilité ou A2-H1 échoue.
- A2-H1 passe seulement si la stabilité inter-histoires atteint les seuils de fiabilité préenregistrés et si le signe de l'effet est conservé.

**Graines proposées :** 7600–7609, une graine par histoire. Conserver les mêmes dix graines pour chaque matrice afin de permettre les comparaisons appariées.

**Coût estimé :** environ 4 minutes.

**Critère d'arrêt**
- Arrêter l'interprétation prédictive si ICC < 0,60 ou si les signes changent de façon non reproductible entre histoires.
- Appliquer le garde-fou prévu : si \(\rho\) corrigé > 0,90 mais que A2-H1 échoue, ne pas retenir la corrélation corrigée comme preuve ; conclure que la correction repose sur une mesure insuffisamment fiable.
- Si A2-H1 échoue, suspendre A3 : une intervention sur un signal trop bruité ne permettrait pas une interprétation causale solide.

**Niveau visé :** N2.

### A3 — Intervention causale sur le régime dynamique

**Hypothèse A3-H1.** À matrice \(W\) constante, la variation de \(\beta\) dans \(\tanh(\beta(Wx+W_{in}u))\) modifie le régime dynamique et produit une variation mesurable de \(\lambda\).

**Hypothèse A3-H2.** La variation de \(\lambda\) induite à matrice constante est associée à une variation intra-matrice de MC et/ou de NMSE. Cette hypothèse est distincte de la simple corrélation entre matrices.

**Design**
- Garder \(W\), \(W_{in}\), les entrées et les conditions initiales fixes à l'intérieur de chaque bloc.
- Manipuler uniquement \(\beta\), dans l'intervalle 0,8 à 1,2.
- Mesurer \(\lambda(\beta)\), MC(\beta), NMSE(\beta), la dérive de l'état moyen et le conditionnement Gram.
- Analyser les pentes intra-matrice, puis agréger les pentes entre matrices.
- Ajouter des contrôles de saturation de tanh et de stabilité numérique.
- Ne pas confondre l'effet de \(\beta\) avec une modification de \(W\) : la matrice doit rester identique dans chaque série.

**Seuils confirmatoires proposés**
- Manipulation effective : variation de \(\lambda\) supérieure à la tolérance numérique préenregistrée et monotonicité vérifiée sur l'intervalle testé.
- Effet intra-matrice : pente non nulle avec IC à 95 % excluant zéro.
- Taille minimale d'effet : \(|\rho_{intra}|\ge 0,30\) ou seuil équivalent de pente standardisée défini avant exécution.
- Rapporter séparément les effets sur MC et NMSE ; ne pas remplacer l'un par l'autre.

**Graines proposées :** 7700–7719.

**Coût estimé :** environ 2 minutes.

**Critère d'arrêt**
- Arrêter l'hypothèse causale si la pente intra-matrice est compatible avec zéro malgré une manipulation effective de \(\lambda\).
- Si \(\beta\) ne modifie pas effectivement \(\lambda\), classer l'intervention comme non informative, et non comme réfutation de A3-H2.
- Si l'effet n'existe que sur une seule famille ou une seule zone de \(\beta\), limiter explicitement la conclusion à cette zone.

**Niveau visé :** N3.

### A4 — Validation externe sur tâches et familles distinctes

**Hypothèse A4-H1.** Les relations retenues après A2 et A3 prédisent une partie de la performance sur des tâches de dynamique et de mémoire qui n'ont pas servi à construire le panel initial.

**Hypothèse A4-H2.** Les relations restent observables dans plusieurs familles réelles, sans dépendre d'une seule topologie ou d'un seul régime.

**Design**
- Tâches : NARMA-30, Mackey–Glass, Lorenz et tâche de mémoire pure.
- Ajouter trois familles réelles distinctes, choisies et gelées avant l'analyse.
- Conserver des protocoles de mesure comparables et documenter les différences propres à chaque tâche.
- Évaluer les prédictions sans recalibrer les seuils sur les données de test.
- Publier les résultats par tâche et par famille, ainsi qu'une synthèse agrégée.
- Pour chaque tâche, rapporter les échecs de convergence, exclusions et queues extrêmes.

**Seuils confirmatoires proposés**
- Transfert minimal : effet dans le sens prédit et IC à 95 % excluant zéro sur au moins 4 des 7 domaines (4 tâches + 3 familles).
- Pas de généralisation si les résultats sont dominés par une seule tâche.
- Pour chaque domaine où une AUC est pertinente : AUC ≥ 0,70 ; ne pas imposer une AUC à une tâche qui ne définit pas de classification valide.
- Les seuils de corrélation A1 ne sont pas automatiquement transférés à des métriques ou tâches de nature différente.

**Graines proposées :** 7800–7829, réparties par tâche et famille selon une table gelée dans le pré-enregistrement.

**Coût estimé :** environ 3 minutes.

**Critère d'arrêt**
- Arrêter la revendication de transfert si l'effet échoue sur au moins deux tâches/domaines indépendants.
- Si les tâches synthétiques passent mais les familles réelles échouent, conclure à une validité limitée aux tâches synthétiques.
- Si deux domaines échouent, ne pas ajouter de nouvelles tâches après coup pour compenser ; une extension doit être un protocole exploratoire séparé.

**Niveau visé :** N4.

### A5 — Pré-enregistrement, gel des artefacts et contrôle des biais

**Hypothèse A5-H1.** Un protocole gelé, des graines séparées et une correction de multiplicité réduisent le risque de sélection a posteriori et permettent à un tiers de reproduire les décisions.

**Design**
- Gabarit de pré-enregistrement par axe : hypothèses, variables, unités d'analyse, exclusions, seuils, tests, IC, coût et critères d'arrêt.
- Geler les matrices, les paramètres, les tâches, les versions de code et les artefacts de calibration avant l'évaluation.
- Séparer graines de calibration, de validation interne et de test externe.
- Documenter les graines et leur rôle ; pour N5, l'équipe de réplication peut utiliser des graines non communiquées à l'équipe d'origine avant la fin de l'analyse.
- Appliquer Holm par axe aux hypothèses confirmatoires ; fixer \(\alpha=0,05\) au niveau de chaque famille d'hypothèses confirmatoires.
- Enregistrer les résultats négatifs et les arrêts anticipés.
- Générer un manifeste avec SHA-256 des fichiers gelés, commandes, versions et journaux.

**Seuils**
- 100 % des hypothèses confirmatoires définies avant exécution.
- 100 % des graines et artefacts associés à un rôle explicite.
- 0 modification silencieuse des seuils après observation.
- Toutes les analyses post hoc étiquetées exploratoires.
- Holm appliqué aux tests confirmatoires de chaque axe.

**Graines proposées :** aucune graine de calcul propre. Registre central des plages A1–A4 ; plage réservée à la réplication indépendante N5 : 7900–7999, à adapter par le tiers sans révéler ses graines avant le gel de ses résultats.

**Coût calcul estimé :** aucun coût de calcul significatif ; temps humain de préparation, gel et audit non inclus.

**Critère d'arrêt**
- Aucun axe confirmatoire ne démarre si les hypothèses, seuils, graines, exclusions ou scripts ne sont pas gelés.
- Toute modification après ouverture des résultats invalide le statut confirmatoire de l'analyse concernée ; elle doit être versionnée comme nouvelle analyse.
- Si les artefacts ne permettent pas une reproduction indépendante, le niveau N5 n'est pas atteint.

**Niveau visé :** transversal à N0–N5 ; condition obligatoire pour N5.

---

## 5. Ordre d'exécution et dépendances

### Ordre retenu après le test apparié NMSE

1. **A5 — pré-enregistrement minimal** : geler les hypothèses, seuils, graines et scripts avant toute nouvelle mesure.
2. **A2 — dix histoires** : mesurer d'abord la fiabilité. Une intervention sur un signal bruité ne permet pas une conclusion causale.
3. **A3 — intervention causale** : si A2 établit une fiabilité suffisante, tester l'effet intra-matrice de \(\beta\).
4. **A1 — réplication de recette** : confirmer ensuite que le résultat de référence n'est pas un artefact du chemin numérique ou de l'échantillonnage.
5. **A4 — validation externe** : seulement après stabilisation des mesures et des mécanismes.

**Pourquoi A2 et A3 deviennent prioritaires :** le test apparié NMSE a fait réapparaître une association performance positive (+0,328), mais inférieure au seuil +0,40 ; le canal mémoire reste nul. La question prioritaire n'est donc plus seulement de répéter le panel initial. Il faut établir la fiabilité des histoires, puis déterminer si une intervention à matrice constante modifie réellement le canal observé.

**Dépendance impérative :** A3 ne doit pas être interprété causalement si A2 échoue sur la fiabilité de la mesure. A1 peut être exécuté séparément comme diagnostic numérique, mais ne remplace ni A2 ni A3.

### Budget de calcul

| Axe | Coût estimé |
|---|---:|
| A1 | ~1 min |
| A2 | ~4 min |
| A3 | ~2 min |
| A4 | ~3 min |
| A5 | — |
| **Total A1–A4** | **~10 min** |

Le coût total est indicatif. Toute différence importante entre durée prévue et durée réelle doit être consignée dans le journal.

---

## 6. Matrice de décision finale

| Résultat | Conclusion autorisée | Conclusion interdite |
|---|---|---|
| A1 échoue dans les deux chemins | La réplication de la recette n'est pas confirmée | « La métrique est inutile partout » |
| A2 échoue | La mesure est trop instable pour soutenir l'interprétation prévue | « La correction d'atténuation prouve la relation » |
| A3 pente intra-matrice nulle malgré manipulation effective | L'hypothèse causale testée n'est pas soutenue | « Toute causalité est impossible » |
| A4 échoue sur au moins deux tâches/domaines | Le transfert externe prévu échoue dans ce périmètre | « Aucun transfert n'est possible sur aucun modèle » |
| A1–A4 passent leurs seuils | Preuve robuste dans le domaine et les conditions testés | « Loi universelle » |
| Réplication indépendante N5 réussie | Résultat répliqué par un tiers dans le périmètre testé | « Généralisation universelle » |

---

## 7. Limites à conserver dans toute publication

- L'appariement actuel porte sur la médiane de fenêtre, pas sur l'ensemble des distributions ; les topologies creuses conservent des queues extrêmes.
- La mesure de dérive compare deux segments d'une même trajectoire ; elle ne constitue pas une intervention indépendante.
- Le conditionnement Gram est fortement colinéaire au rang (Spearman −0,943) ; ne pas présenter ces deux mesures comme deux mécanismes indépendants sans analyse supplémentaire.
- Le résiduel de \(\lambda\) après contrôle reste de 0,416 ; une partie importante du signal demeure inexpliquée.
- Aucun des six mécanismes évalués ne satisfait simultanément les critères de dominance définis (chute ≥ 0,30 et résiduel < 0,30).
- Les résultats ESN ne démontrent pas un gain de quantification LLM. Le transfert vers la quantification exige des expériences dédiées sur modèles, activations, métriques fonctionnelles et budgets de bits.
- Les chiffres FID non accessibles ou non vérifiables sont exclus des preuves quantitatives de ce document. Ils pourront être réintroduits uniquement avec artefacts, scripts, données et commandes vérifiables.
- Les chiffres PSI_Q sont conservés comme résultats du document local, mais leur forte corrélation avec Z (+0,99648) impose de démontrer une valeur prédictive incrémentale avant de les utiliser comme critère de décision.

---

## 8. État d'exécution

| Élément | État au 2026-11-29 |
|---|---|
| Test hors-recette brut | Exécuté |
| Test apparié NMSE | Exécuté ; résultat +0,328, sous le seuil +0,40 |
| Analyse des mécanismes | Exécutée ; aucun mécanisme dominant |
| A1 | À exécuter |
| A2 | À exécuter ; priorité élevée |
| A3 | À exécuter après validation de fiabilité A2 |
| A4 | À exécuter en dernier |
| A5 | À finaliser avant les nouveaux tests |
| Tests locaux rapportés | 163 tests OK |
| Compilation rapportée | `py_compile` OK |
| YAML rapporté | valide |
| Smoke CI rapporté | 36 matrices décidées, code de sortie 0 |
| Commits rapportés par l'auteur | `0577627`, `77da4f8`, `1624ff9` |
| Synchronisation distante rapportée | 23 commits en avance sur `origin/main`, aucun push |

**Important :** les tests, commits et états Git de la dernière section sont rapportés dans les éléments fournis pour la rédaction. Ils n'ont pas été réexécutés ni vérifiés par cette création de document.

---

## 9. Références internes

- `docs/ALT_GENERATOR_OOR_2026-11-29.md`
- `docs/MECHANISM_RANK_REINJECTION_2026-11-29.md`
- `docs/TRANSCRIPT_CLAIMS_CHECK_2026-11-29.md`
- `docs/evidence/2026-11-29/RUN_LOG.md`
- Artefacts JSON associés au test hors-recette, à l'appariement NMSE et aux analyses de mécanismes dans `docs/evidence/2026-11-29/`

Ces références sont des chemins internes attendus ; vérifier leur présence dans le dépôt avant publication si le contenu est déplacé ou renommé.
