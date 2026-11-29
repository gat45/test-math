# LoopedQwen × Geniex — rapport d’intégration et tests mathématiques

**Dépôt de destination :** https://github.com/gat45/test-math  
**Statut :** rapport de recherche et spécification de tests. Les hypothèses sont conservées comme hypothèses ; elles ne sont ni supprimées ni présentées comme des résultats établis.  
**Périmètre :** principes et algorithmes documentés dans LoopedQwen, pistes expérimentales associées et intégration possible dans Geniex Quant Kit / Qwen3.8-27B.

## 1. Règles de lecture et de preuve

- **SOURCE** : élément explicitement présent dans un fichier de code ou une publication citée.
- **HYPOTHÈSE** : proposition de recherche conservée telle quelle pour investigation ; elle peut être confirmée, nuancée ou réfutée.
- **À TESTER** : vérification mathématique ou expérimentale proposée, non réputée exécutée.
- **MESURÉ** : réservé à un résultat accompagné de son modèle, corpus, commande, seed, versions, manifeste et logs.

Un test synthétique ne constitue pas une validation end-to-end sur Qwen3.8-27B. Ne pas confondre 96 applications effectives de blocs avec 96 jeux de poids distincts. Q01–Q08 restent la baseline indépendante ; les travaux Q09–Q14 sont additifs et ne doivent pas modifier rétroactivement les résultats antérieurs.

## 2. Socle Geniex à réutiliser

Les briques existantes doivent être étendues plutôt que réécrites :

- `agent/bricks/kl.py` : comparaison des distributions de logits, KL, PPL et statistiques de queue.
- `agent/bricks/optimize.py` : solveur de budget et choix de candidats, avec granularité pouvant descendre au tenseur.
- `agent/fid010/sensitivity.py` : fake-quant un tenseur à la fois, ΔPPL par domaine, MSE logits et flip top-1.
- `agent/fid010/layer_sens.py` : mesure d'états cachés sur couches partielles du modèle.
- `tools/gguf_kit.py` : census, typefile, diff et vérification.
- `PROTOCOLE.md` : source haute précision, corpus/ancre, quantification fraîche, seuil de bruit, benchmark, garde mémoire et manifeste.

Les décisions finales de quantification doivent être prises et auditables à la granularité **tenseur individuel**. Les agrégats par famille ou couche restent des vues secondaires.

Sources Geniex :
- https://github.com/gat45/geniex-quant-kit
- https://github.com/gat45/geniex-quant-kit/blob/main/PROTOCOLE.md
- https://github.com/gat45/geniex-quant-kit/blob/main/agent/bricks/kl.py
- https://github.com/gat45/geniex-quant-kit/blob/main/agent/bricks/optimize.py
- https://github.com/gat45/geniex-quant-kit/blob/main/agent/fid010/sensitivity.py
- https://github.com/gat45/geniex-quant-kit/blob/main/agent/fid010/layer_sens.py

## 3. Contexte LoopedQwen à préserver

Le projet externe étudie une base Qwen3.8-27B avec 64 couches distinctes et une région récurrente L24–39. Avec T=3, le chemin comporte 24 + 16×3 + 24 = 96 applications de blocs, mais les 16 blocs récurrents partagent leurs poids : ce ne sont pas 96 jeux de paramètres distincts.

L'adaptateur rapporté est d'environ 62,85 M paramètres (~0,23 %, environ 240 MB). Les gains publiés par l'auteur (LCB v6 72,6→78,9 ; AIME24 93,3→96,7 ; réduction de tokens) restent des résultats rapportés par l'auteur, sans réplication indépendante établie ici. Les tests de transfert communiqués sont mixtes. Les affirmations Bonsai/MTP sont spécifiques à des environnements documentés (notamment Mac/MLX) et ne doivent pas être extrapolées à CUDA/vLLM. Aucun chemin llama.cpp/GGUF n'est établi dans les sources examinées.

Source principale : https://github.com/jasontitus/loopedqwen

## 4. Q09 — Gauge Folding

**HYPOTHÈSE conservée :** équilibrer les colonnes avant quantification peut réduire l'erreur de quantification tout en préservant la fonction avant quantification.

### Algorithme et principes documentés

Dans `scripts/build_loop_mixed_pack.py`, G1 et G2 sont explicitement identifiables :

- **G1** : groupe les projections qui partagent `input_layernorm` — Q/K/V pour l'attention classique ; ou `in_proj_qkv`, `in_proj_z`, `in_proj_a`, `in_proj_b` pour linear attention.
- **G2** : groupe `gate_proj` et `up_proj`, qui partagent `post_attention_layernorm`.
- **G3** : piste/hypothèse conservée dans le programme de recherche. Son implémentation dans ce script précis n'est pas établie ; son statut reste donc ouvert.

Pour un groupe de colonnes (g), le script calcule une échelle RMS agrégée :

\[
\sigma_j=\sqrt{\frac{\sum_W\sum_r W_{rj}^{2}}{\sum_W n_{rows}(W)}+\epsilon}
\]

\[
\mu_g=\exp\left(\frac{1}{64}\sum_{j\in g}\log(\max(\sigma_j,\epsilon))\right)
\]

\[
s_j=\operatorname{clip}\left((\mu_g/\max(\sigma_j,\epsilon))^{\alpha},1/\text{maxScale},\text{maxScale}\right)
\]

Paramètres observés : `group_size=64`, `alpha=0.5`, `max_scale=4.0`, `eps=1e-6`. La compensation porte sur les poids et la norme (`norm.weight /= s`, `W[:,j] *= s_j`) ; les facteurs LoRA sont compensés en conséquence. Le code recalcule le scale effectif après arrondi BF16 de la norme. Il compare aussi une MSE fonctionnelle sur vecteurs probes gaussiens entre quantification sans jauge et avec jauge ; ce garde-fou local ne prouve pas un gain sur activations réelles.

### Tests mathématiques proposés

1. **Invariance avant quantification** : vérifier numériquement (WS(S^{-1}x)=Wx), en float de référence.
2. **Round-trip** : appliquer jauge puis inverse ; mesurer erreur relative tenseur par tenseur.
3. **Bornes** : vérifier (1/4\leq s_j\leq4), absence de NaN/Inf et comportement des colonnes nulles via `eps`.
4. **Compensation BF16** : contrôler que la compensation utilise les valeurs effectivement stockées après arrondi.
5. **Reproduction du garde-fou** : réexécuter la comparaison MSE sur probes gaussiens, sans assimiler ce test à une preuve de qualité générale.
6. **Évaluation réelle** : comparer avec/sans jauge sur activations et prompts alignés ; mesurer MSE logits, KL tokenwise, ΔPPL, flip top-1, P95/P99/max.
7. **Ablations** : G1 seul, G2 seul, G1+G2 ; G3 seulement comme variante expérimentale étiquetée hypothèse.

Critère : invariance pré-quantification obligatoire ; amélioration post-quantification supérieure au bruit de mesure sur plusieurs domaines pour accepter le candidat.

Source :
- https://github.com/jasontitus/loopedqwen/blob/main/scripts/build_loop_mixed_pack.py

## 5. Q10 — Retention Probe

**HYPOTHÈSE conservée :** l'accord des distributions entre T=1 et T>1 peut quantifier la rétention comportementale à travers les passes récurrentes.

Le script `scripts/retention_probe.py` compare T=1 à des passes demandées sur des prompts d'instruction tenus à l'écart, en utilisant une fenêtre finale de 64 positions par prompt. Il calcule KL tokenwise, accord top-1 et overlap top-5. Les agrégats `kl_p95` de la source portent sur des moyennes par prompt.

### Tests mathématiques proposés

1. Recalculer KL, top-1 agreement et top-5 overlap à partir des logits sauvegardés.
2. Vérifier KL nulle (à la précision numérique) pour des logits identiques et non-négativité de KL.
3. Tester distributions extrêmes, logits constants, fortes différences et stabilité numérique.
4. Ajouter P50/P95/P99/max **tokenwise**, en complément des statistiques par prompt ; conserver les deux niveaux.
5. Tester T=1,2,3,4 et rapporter chaque domaine séparément.
6. Vérifier l'alignement exact des prompts, positions et fenêtres comparées.
7. Croiser les calculs avec `agent/bricks/kl.py` pour éviter une seconde implémentation divergente.

Sources :
- https://github.com/jasontitus/loopedqwen/blob/main/scripts/retention_probe.py
- https://github.com/gat45/geniex-quant-kit/blob/main/agent/bricks/kl.py

## 6. Q11 — Mixed Precision Pack et allocation adaptative

**HYPOTHÈSE conservée :** allouer les bits selon la sensibilité mesurée par tenseur peut obtenir un meilleur compromis qualité/taille qu'un profil uniforme.

### Plan fixe source

Le script Mixed Pack utilise L0/L23/L63 et `lm_head` en 8 bits, L24–39 en 6 bits et les autres couches en 4 bits ; `group_size=64`. L'embedding est conservé depuis la source ou quantifié selon un paramètre explicite. L'estimation rapportée est d'environ 17,2 GB ; elle n'est pas une validation complète et ne satisfait pas, en l'état, la cible utilisateur inférieure à 10 Go.

### Tests mathématiques proposés

1. Reproduire le coût réel depuis le census GGUF, métadonnées, padding et alignement inclus.
2. Vérifier le solveur comme problème multi-choix sous contrainte de taille.
3. Comparer plan uniforme, Mixed Pack fixe source et allocation adaptative Geniex.
4. Produire une ligne par tenseur : type source/candidat, octets réels, sensibilité mesurée ou estimée, ΔPPL, KL, domaine et statut.
5. Ne pas sommer les ΔPPL individuels pour prédire la qualité du modèle composé ; quantifier et évaluer le modèle complet.
6. Traiter <10 Go comme contrainte de faisabilité, pas comme résultat présumé.
7. Vérifier l'optimalité du solveur sur petits cas exhaustifs, puis comparer heuristique et optimum.
8. Mesurer qualité, latence, RAM/VRAM et offload avec exactement le même protocole.

Sources :
- https://github.com/jasontitus/loopedqwen/blob/main/scripts/build_loop_mixed_pack.py
- https://github.com/gat45/geniex-quant-kit/blob/main/agent/bricks/optimize.py
- https://github.com/gat45/geniex-quant-kit/blob/main/agent/fid010/sensitivity.py

## 7. Q12 — Form-A U-1 / Hadamard

**HYPOTHÈSE conservée :** une rotation orthogonale par blocs et un quantificateur de réseau avec contraintes de syndrome pourraient améliorer le compromis erreur/bit. Cette piste reste expérimentale ; aucune validation end-to-end complète sur Qwen3.8-27B n'est établie.

### Algorithme documenté dans la source

Le code définit une matrice Hadamard signée Sloane Had.16.3 de dimension 16×16, normalisée (R=H/4), avec (H^TH=HH^T=16I). La rotation se fait par blocs de 16. Le quantificateur A16/Barnes–Wall rapproche chaque coordonnée de candidats pair/impair (floor/ceil), puis choisit une solution respectant les contraintes de syndrome via un treillis exact à 32 états. Le contrôle est de type code étendu Hamming [16,11,4]. Constantes relevées : `U1_GROUP_SIZE=32`, `U1_BPW=4.5`, protection MXFP8 `group_size=32`, `8.25 bpw`.

### Tests mathématiques proposés

1. **Orthogonalité** : vérifier (H^TH=HH^T=16I) et (R^TR=I).
2. **Round-trip rotation** : vérifier (R^TRx=x), erreur max et RMS sur vecteurs déterministes/aléatoires.
3. **Packing/unpacking** : vérifier aller-retour exact des symboles et métadonnées, cas limites inclus.
4. **Syndrome** : valider les mots admis puis injecter erreurs simples/doubles et contrôler le syndrome.
5. **Treillis** : comparer le treillis 32 états à une énumération exhaustive sur sous-problèmes réduits.
6. **Comptabilité** : bits réellement stockés, overhead et bpw effectif ; distinguer 4,5 bpw cible du coût mesuré.
7. **Qualité** : MSE poids/activations, KL/PPL et tests par couche et tenseur après intégration.
8. **Robustesse** : valeurs nulles/extrêmes, tailles non multiples de 16/32, rejet NaN/Inf.

Source :
- https://github.com/jasontitus/loopedqwen/blob/main/vllm_looped_qwen38/vllm_looped_qwen38/form_a_u1_quant.py

## 8. Q13 — Diagnostics latents et propagation d'erreur récurrente

**HYPOTHÈSE conservée :** une petite erreur locale peut s'amplifier au fil des passes récurrentes ; la sensibilité dépend du Jacobien local et des gates.

### Diagnostics effectivement émis par latent_diag.py

- norme de l'état poolé par passage ;
- dérive relative entre passages consécutifs ;
- cosinus entre états poolés ;
- norme et maximum absolu de `gamma` ;
- norme de `kappa-1` ;
- norme de Frobenius de (B@A) ;
- paramètres du workspace d'entrée lorsqu'ils existent.

### Modèle d'erreur à tester

Pour (h_{p+1}=F(h_p)) et (hat h_{p+1}=hat F(hat h_p)) :

\[
\delta_p=\hat F(h_p)-F(h_p)
\]

\[
e_{p+1}\approx J_F(h_p)e_p+\delta_p
\]

Suivre aussi (R_p=E_p/E_1), avec une définition explicite de (E_p) (norme d'erreur, KL ou erreur d'état, sans les mélanger).

### Tests mathématiques proposés

1. Valider chaque métrique latente sur tenseurs synthétiques dont la valeur attendue est connue.
2. Vérifier invariance au changement d'échelle lorsque la métrique prétend être normalisée.
3. Comparer l'approximation Jacobienne à une différence finie sur petit modèle.
4. Mesurer (E_p), (R_p), cosinus, normes, gates et dérive pour T=1,2,3,4.
5. Séparer erreur due à la quantification, erreur de récurrence et variation due à l'entrée.
6. Rechercher amplification transitoire et dérive cumulative ; vérifier que les conclusions résistent aux seeds et domaines.
7. Corréler les diagnostics avec KL/PPL et qualité de tâche, sans traiter une corrélation comme une causalité.

Source :
- https://github.com/jasontitus/loopedqwen/blob/main/scripts/latent_diag.py

## 9. Q14 — LoopCD

**HYPOTHÈSE conservée :** une correction à partir de la différence entre état final et état de référence peut améliorer le décodage récurrent à coût additionnel faible, sous réserve de stabilité.

Forme à investiguer :

\[
h_{CD}=h_{final}+\omega(h_{final}-h_{reference})
\]

La normalisation/RMS peut être déterminante et doit être enregistrée comme variante, pas cachée dans l'implémentation.

### Tests mathématiques et expérimentaux proposés

1. (omega=0) doit reproduire exactement le contrôle sans correction.
2. Tester une grille positive/négative de (omega), annoncée avant l'évaluation.
3. Mesurer norme d'état, RMS, cosine, KL, PPL et taux de génération invalide.
4. Comparer avec et sans normalisation ; enregistrer précisément la formule retenue.
5. Mesurer tokens générés, latence/token, mémoire et coût de calcul.
6. Comparer à budget de latence ou de calcul égal, pas uniquement à nombre de tokens égal.
7. Évaluer tâches simples et complexes pour détecter arrêt prématuré ou dégradation du raisonnement long.
8. Répliquer sur seeds/prompts tenus à l'écart.

LoopCD est une piste de décodage/récurrence, pas une méthode de compression des poids.

Sources :
- https://github.com/jasontitus/loopedqwen
- https://arxiv.org/abs/2610.02185

## 10. Matrice de campagne

| ID | Axe | Hypothèse à éprouver | Test minimal | Critère d'échec |
|---|---|---|---|---|
| Q09 | Gauge Folding | équilibrage utile après quantification | invariance + ablation G1/G2 + activations réelles | invariance cassée ou gain sous le bruit |
| Q10 | Retention Probe | accord T=1/T>1 informatif | KL/top-1/top-5, quantiles tokenwise | métriques non reproductibles ou fenêtres désalignées |
| Q11 | Allocation adaptative | meilleur Pareto qualité/taille | solveur exact sur petit cas + modèle complet | budget dépassé ou qualité inférieure au plan de référence |
| Q12 | Form-A U-1 | réseau/Hadamard améliore erreur par bit | orthogonalité, syndrome, round-trip, packing | échec d'invariant ou overhead annulant le gain |
| Q13 | Propagation | erreur locale amplifiée selon passes | Jacobien/différence finie + T=1..4 | mesures instables ou sans lien reproductible |
| Q14 | LoopCD | correction utile à coût comparable | (omega=0), grille, stabilité et benchmark | pas de gain à coût égal ou instabilité |

## 11. Boucle de vérification obligatoire

- **G0 — Provenance :** figer commit source, hash des fichiers, version des dépendances et URLs.
- **G1 — Reproduction :** reproduire d'abord le comportement source, sans modification.
- **G2 — Tests unitaires mathématiques :** invariants, cas limites, propriétés exactes et tests de régression.
- **G3 — Référence numérique :** comparer float64/float32 et quantifier les erreurs d'arrondi.
- **G4 — Ablation :** isoler chaque mécanisme, ne pas cumuler plusieurs nouveautés dans le premier test.
- **G5 — Mesure modèle :** activations/logits réels, corpus figé, fenêtres alignées, seeds publiées.
- **G6 — Généralisation :** domaines distincts et prompts tenus à l'écart.
- **G7 — Coût :** taille fichier réelle, RAM/VRAM, latence, tokens/s et offload.
- **G8 — Red Team :** chercher contre-exemples, cas dégénérés, régressions et fuite de données.
- **G9 — Réplication :** relancer depuis un environnement propre à partir du manifeste.
- **G10 — Décision :** ACCEPT / REVISE / REJECT par hypothèse, avec preuves et limites.

Chaque expérience doit enregistrer : identifiant, hypothèse, source, commit, fichier/hash, modèle exact, corpus et split, seed, commande, environnement matériel/logiciel, métriques brutes, agrégats, seuils, résultat négatif éventuel et décision.

## 12. Contraintes matérielles et limites d'interprétation

La voie officielle vLLM décrite pour le modèle complet impose des ressources supérieures aux machines locales disponibles dans le contexte du projet. Les contraintes CUDA/FP8 et MLX/Bonsai sont propres à leurs environnements documentés. Ne pas présenter une exécution partielle, un proxy synthétique ou un test CPU comme validation du modèle complet.

Le Mixed Pack fixe estimé à ~17,2 GB ne satisfait pas la cible <10 Go. L'allocation adaptative doit être étudiée par tenseur, puis validée sur un artefact complet. Les gains de Gauge Folding sur probes gaussiens, les métriques Retention, les diagnostics latents et les résultats de LoopCD sont des preuves de portée limitée tant qu'ils ne sont pas confirmés sur activations, corpus et tâches réels.

## 13. Sources — URLs complètes

### LoopedQwen
- Dépôt : https://github.com/jasontitus/loopedqwen
- Mixed Pack / Gauge Folding : https://github.com/jasontitus/loopedqwen/blob/main/scripts/build_loop_mixed_pack.py
- Retention Probe : https://github.com/jasontitus/loopedqwen/blob/main/scripts/retention_probe.py
- Diagnostics latents : https://github.com/jasontitus/loopedqwen/blob/main/scripts/latent_diag.py
- Form-A U-1 : https://github.com/jasontitus/loopedqwen/blob/main/vllm_looped_qwen38/vllm_looped_qwen38/form_a_u1_quant.py
- Pistes ouvertes : https://github.com/jasontitus/loopedqwen/blob/main/docs/TO_EXPLORE.md
- Papier LoopCD : https://arxiv.org/abs/2610.02185

### Geniex Quant Kit
- Dépôt : https://github.com/gat45/geniex-quant-kit
- Protocole : https://github.com/gat45/geniex-quant-kit/blob/main/PROTOCOLE.md
- KL : https://github.com/gat45/geniex-quant-kit/blob/main/agent/bricks/kl.py
- Solveur budget : https://github.com/gat45/geniex-quant-kit/blob/main/agent/bricks/optimize.py
- Sensibilité tenseur : https://github.com/gat45/geniex-quant-kit/blob/main/agent/fid010/sensitivity.py
- Sensibilité couche : https://github.com/gat45/geniex-quant-kit/blob/main/agent/fid010/layer_sens.py

---

**Conclusion opérationnelle :** conserver les algorithmes et principes sources, garder toutes les hypothèses visibles, et les transformer en tests falsifiables. Aucune hypothèse Q09–Q14 ne doit être effacée au seul motif qu'elle n'est pas encore confirmée ; son statut et ses preuves doivent rester explicites.
