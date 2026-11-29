# test-math — RNN, DMFT, non-normalité, pseudospectre, Ψ / Φ et hypothèse BBP

Dépôt de recherche avec métrologie spectrale, scripts d'analyse et banc synthétique de réfutation. Les formules prédictives du projet restent des hypothèses tant que les cibles, validations externes et données indépendantes ne les confirment pas.

## Navigation principale

- [Audit croisé dépôt × littérature et plan d'investigation (2026-11-29)](docs/LITERATURE_CROSS_AUDIT_2026-11-29.md)
- [LoopedQwen × Geniex — algorithmes, hypothèses Q09–Q14 et tests mathématiques](docs/LOOPEDQWEN_MATH_INTEGRATION.md)
- [Contrats mathématiques synthétiques Q09–Q14](tests/test_loopedqwen_math.py) — invariants unitaires, pas une validation LLM end-to-end.

- **[Registre complet des questions et axes d'investigation](docs/RESEARCH_QUESTIONS_AND_INVESTIGATION_MATRIX_2026-11-29.md)** — 89 questions Q01–Q89, 14 axes transversaux, priorités P0–P3, contrat de données, comparateurs et boucles de vérification.
- [Revue de littérature — croisements i/k, quantification, spectre, Jacobiennes et MoE](docs/FACTOR_IK_LITERATURE_REVIEW_2026-11-29.md)
- [Rapport scientifique RNN / DMFT / BBP](docs/RNN_DMFT_BBP_AUDIT.md)
- [Audit du code expérimental fourni](docs/EXTENDED_RNN_CODE_AUDIT_2026-11-29.md)
- [Plan de revue croisée et investigations](docs/REVIEW_AND_INVESTIGATION_PLAN_2026-11-29.md)
- [Métrologie spectrale : équations et questions ouvertes](docs/SPECTRAL_METROLOGY_EQUATIONS_AND_OPEN_QUESTIONS_2026-11-29.md)
- [Cadre spectral consolidé](docs/SPECTRAL_FRAMEWORK_CONSOLIDATED.md)
- [Hypothèses contrôlées de criticité H1–H8](docs/CONTROLLED_CRITICALITY_HYPOTHESES_2026-11-29.md)

## Modèles prédictifs

- [Ψ : intégration, définitions, variantes et protocole de réfutation](docs/PSI_PREDICTIVE_MODEL_INTEGRATION_2026-11-29.md)
- [Implémentation Ψ](scripts/psi_model.py)
- [Tests unitaires Ψ](tests/test_psi_model.py)
- [Sélection M1–M4 et validation de Φ](docs/M1_M4_MODEL_SELECTION.md)
- [Script de sélection M1–M4](scripts/rnn_model_selection.py)
- [Audit étendu M0–M4, Lyapunov, LOFO/LODO et bootstrap](scripts/rnn_extended_audit.py)

## Métrologie et expériences

- [Framework spectral](scripts/spectral_framework.py)
- [Tests du framework spectral](tests/test_spectral_framework.py)
- [Expériences de criticité contrôlée](scripts/criticality_hypotheses.py)
- [Tests de criticité](tests/test_criticality_hypotheses.py)
- [Tests d'hypothèses RNN](scripts/rnn_hypothesis_tests.py)
- [Workflow CI](.github/workflows/rnn-validation.yml)

## Questions centrales

| Axe | Questions à résoudre |
|---|---|
| Spectre | Exactitude de rho, invariances, sensibilité numérique et conditionnement |
| Non-normalité | H suffit-il ? Relation avec puissances, résolvante et pseudospectre |
| Rang effectif | PR ou entropique ? Apport indépendant de rho et H |
| Dynamique | Seuil local, contraction et Lyapunov sont-ils distincts ? |
| DMFT | Quelles hypothèses d'ensemble et de limite N→∞ s'appliquent ? |
| Ψ | La loi améliore-t-elle les baselines sur matrices non vues ? |
| BBP | Quelle cible, quel bulk, quel spike et quel modèle nul ? |
| Φ | Le seuil 0.773 et lambda=-0.07 se transfèrent-ils hors échantillon ? |
| Statistiques | Fuite, nested CV, bootstrap groupé, puissance, multiplicité et calibration |
| Généralisation | Matrices normales, Jordan, gaussiennes, creuses, faible rang, blocs et données réelles |
| ESN | Les descripteurs améliorent-ils mémoire, prédiction et robustesse à coût égal ? |
| Reproductibilité | Seeds, manifestes, versions, artefacts et résultats négatifs |

Le registre complet détaille les 89 questions, les expériences, critères de réfutation et livrables.

## Démarrage

Python 3.10+ et NumPy :

    python -m pip install -r requirements.txt
    python -m py_compile scripts/*.py
    python -m unittest discover -s tests -v

Campagne synthétique :

    python scripts/rnn_extended_audit.py --out results/extended_audit

Validation de Ψ sur les deux cibles proxy :

    python scripts/psi_model.py --dataset results/extended_audit/dataset.csv --target resolvent_peak_grid --out results/psi_resolvent
    python scripts/psi_model.py --dataset results/extended_audit/dataset.csv --target Gmax --out results/psi_transient

## Définitions et précautions

Pour x_(t+1)=tanh(g W x_t) :

- Stabilité locale de l'origine : g_local=1/rho(W), si rho(W)>0.
- Contraction globale suffisante : ||gW||_2<1.
- Lyapunov : calcul tangent le long de la trajectoire non linéaire.
- Amplification transitoire : max pour 0≤k≤K de ||(gW)^k||_2.
- Z=alpha_w rho(W) H(W).
- r_eff principal : rang de participation des valeurs singulières.
- Ψ=A Z^gamma exp(-beta/r_eff).

Les seuils local, contractant et Lyapunov ne sont pas interchangeables. Gmax et resolvent_peak_grid sont des cibles proxy synthétiques, pas une statistique BBP. H=0 donne Z=0 et ne doit pas être masqué par un pseudocount arbitraire.

Les paramètres historiques A=2.099, gamma=0.650, beta=0.800, lambda=-0.07, Phi_c=0.773, R²≈0.997 et précision 99,2 % sont des revendications à reproduire. Ils ne sont pas présentés comme des résultats validés.

## Règles de validation

1. Définir la cible indépendamment des prédicteurs.
2. Garder toutes les observations d'un matrix_id dans le même fold.
3. Ajuster normalisation, hyperparamètres et coefficients sur train uniquement.
4. Comparer aux baselines et faire des ablations.
5. Effectuer LOFO et LODO.
6. Rapporter intervalles de confiance, tailles d'effet et résultats négatifs.
7. Reproduire sur des données indépendantes.
8. Distinguer smoke test CI et validation scientifique.

Un R² élevé sur train ou un workflow CI réussi ne valide pas une loi scientifique.


## ESN / NARMA-10 et spectre complet de Lyapunov

- [Protocole et hypothèses Q85–Q89](docs/ESN_NARMA10_FULL_LYAPUNOV_PROTOCOL.md)
- [Benchmark ESN/NARMA-10 + Benettin-QR](scripts/esn_narma10_benchmark.py)
- [Tests Benettin-QR et NARMA-10](tests/test_esn_narma10_benchmark.py)
- [Génération des Jacobiennes tangentes](scripts/rnn_jacobian_trace.py)
- [Produits ordonnés et couplage singulier multi-modes](scripts/ordered_jacobian_diagnostics.py)
- [Diagnostic BBP Wigner-spike](scripts/bbp_wigner_diagnostics.py)

Exécution standard :

    python scripts/esn_narma10_benchmark.py --out results/esn_narma10

Le script conserve les N exposants conditionnels et compare les prédicteurs rho, descripteurs, Ψ, Φ et combinés par LOFO. Les coefficients historiques Ψ/Φ sont des comparateurs verrouillés. Les résultats restent exploratoires jusqu'à nested CV, bootstrap par matrice et validation sur plusieurs dimensions.


- [Rapport critique et plan de remédiation (2026-11-29)](docs/CRITICAL_REVIEW_AND_REMEDIATION_PLAN_2026-11-29.md)


## Jacobiennes ordonnées et BBP Wigner

Générer une trajectoire de Jacobiennes puis analyser les produits temporels et les couplages multi-modes :

    python scripts/rnn_jacobian_trace.py --out results/jacobian_trace --n 32 --gain 1.5
    python scripts/ordered_jacobian_diagnostics.py --input results/jacobian_trace/jacobians.npz --out results/ordered_jacobian --window-length 2 4 8 16 --modes 1 2 4 8

Le diagnostic BBP est défini uniquement pour un spike additif GOE/Wigner :

    python scripts/bbp_wigner_diagnostics.py --out results/bbp_wigner --n 256

L'observable est un vecteur (valeur propre maximale, écart au bord du bulk, recouvrement du vecteur propre). Ne pas transposer les formules Wigner à Ginibre.

## Quantification spectrale — audit exploratoire PSI_Q

- [Rapport PSI_Q / quantification des poids](docs/PSI_QUANTIZATION_AUDIT_2026-11-29.md)
- [Script déterministe sur 84 matrices synthétiques](scripts/psi_quantization_audit.py)

Exécution :

    python scripts/psi_quantization_audit.py --out results/psi_quantization_audit
    python scripts/psi_functional_quantization_audit.py --out results/psi_functional_audit

Le mode --symmetric-codes est conservé comme contrôle : avec l'échelle max-abs actuelle, il est mathématiquement équivalent au mode historique, car le code -qmax-1 est inatteignable. La seconde campagne mesure aussi l'erreur relative de sortie sur activations synthétiques. Aucune des deux ne mesure la qualité fonctionnelle d'un LLM. Les résultats initiaux rapportés sont distingués des résultats recalculés après correction des seeds.


## Recherche multi-facteurs et interactions

- [Rapport multi-facteurs](docs/MULTIFACTOR_INTERACTION_INVESTIGATION_2026-11-29.md)
- [Découverte statistique par paires](scripts/factor_interaction_discovery.py)
- [Indices de Sobol jusqu'à l'ordre 3](scripts/sobol_interaction_benchmark.py)
- [Plans factoriels 2×2 pour la quantification](scripts/quantization_pairwise_design.py)
- [Tests du moteur multi-facteurs](tests/test_factor_interaction_discovery.py)

Exécution :

    python -m unittest discover -s tests -p test_factor_interaction_discovery.py -v
    python scripts/factor_interaction_discovery.py --demo --out results/factor_interactions
    python scripts/sobol_interaction_benchmark.py --kind pair_triple --n 20000 --out results/sobol
    python scripts/quantization_pairwise_design.py design --units layer0,layer1,layer2 --out results/quant_pair_design.csv

Attention : le screening statistique ne prouve pas la causalité. Sobol suppose des entrées indépendantes. Le plan 2×2 prépare des interventions mais ne lance pas lui-même un quantificateur. Aucun test LLM réel n'est inclus.


## LoopedQwen — tests mathématiques Q09–Q14

- [Rapport complet et sources](docs/LOOPEDQWEN_MATH_INTEGRATION.md)
- [Audit croisé avec la littérature](docs/LITERATURE_CROSS_AUDIT_2026-11-29.md)
- [Contrats NumPy Q09–Q14](scripts/loopedqwen_math.py)
- [Tests unitaires Q09–Q14](tests/test_loopedqwen_math.py)

Exécution ciblée :

    python -m unittest discover -s tests -p test_loopedqwen_math.py -v

Le contrôle Hadamard utilise une matrice de Sylvester 16×16 ; il ne prétend pas reproduire la matrice Sloane Had.16.3 ni le codeur treillis A16/Barnes–Wall source. Les tests sont synthétiques et ne valident pas Qwen3.8-27B.
