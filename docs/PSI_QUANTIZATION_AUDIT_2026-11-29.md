# Audit PSI_Q et quantification de poids — 2026-11-29

- Dépôt : https://github.com/gat45/test-math
- Script : [scripts/psi_quantization_audit.py](../scripts/psi_quantization_audit.py)
- Statut : campagne exploratoire synthétique.
- Provenance des chiffres ci-dessous : résultats fournis par l'utilisateur ; non reproduits indépendamment lors de ce commit.

## 1. Formules

Pour les valeurs singulières s_i de W :

r_eff = (sum_i s_i^2)^2 / sum_i s_i^4
Z = s_max / (median(s_i) + epsilon)
Psi_Q = Z * exp(-1/r_eff)

Cible mesurée :

E_b(W) = ||W-Q_b(W)||_F / ||W||_F

Cette cible mesure la reconstruction des poids. Elle ne mesure pas l'erreur fonctionnelle du réseau.

## 2. Résultats rapportés — non reproduits

| Mesure | Valeur |
|---|---:|
| Matrices | 84 |
| Spearman(PSI_Q,E4) | -0.1924 |
| Spearman(Z,E4) | -0.1982 |
| Spearman(r_eff,E4) | +0.2130 |
| Spearman(CREST,E4) | -0.2071 |
| Spearman(PSI_Q,Z) | +0.996701 |
| Spearman(E4,E8) | +0.985058 |
| Pearson(CREST,E4) | -0.297642 |
| r_eff | [2.4,256.0] |
| exp(-1/r_eff) | [0.6636,0.9961] |

Corrélation PSI_Q/Z par famille rapportée : diagheavy 1.0000, gauss 0.9790, heavy 0.9930, lowrank 1.0000, orth 0.1004, rot_heavy 0.9572, spike 1.0000.

Interprétation : PSI_Q est presque monotone avec Z dans cet échantillon. Le facteur exp(-1/r_eff) est proche de 1 pour la plupart des matrices. PSI_Q et Z ne prédisent pas utilement E4 dans ce test. L'apport indépendant de r_eff n'est pas démontré. CREST n'est pas validé.

Ces observations ne réfutent pas toutes les définitions historiques de Psi. Elles concernent cette variante, cette quantification et cette cible.

## 3. Corrections apportées au protocole

Le script initial utilisait hash(kind) dans la graine. Le hash Python peut varier entre processus. Le script versionné utilise des identifiants entiers fixes.

Le générateur orthogonal initial complétait par des zéros certaines matrices lorsque m<n. Le script versionné construit des lignes orthonormales lorsque m<n et des colonnes orthonormales lorsque m>=n. Les résultats peuvent donc différer des valeurs rapportées.

La quantification INT4 initiale utilise la plage [-qmax-1,qmax], avec une échelle fondée sur qmax. Le script conserve ce comportement par défaut pour audit. L'option --symmetric-codes utilise [-qmax,qmax]. Ces campagnes ne doivent pas être mélangées.

## 4. Boucles de vérification

1. Exécuter deux fois le script et comparer les fichiers CSV/JSON.
2. Comparer INT4 legacy-asymmetric et INT4 symmetric.
3. Calculer des intervalles par bootstrap groupé par matrice.
4. Comparer PSI_Q à Z par ablation conditionnelle et validation leave-one-family-out.
5. Mesurer l'erreur fonctionnelle sur activations : ||XW-XQ(W)||/||XW||.
6. Sur un Transformer, mesurer KL logits, perplexité et tâches aval par tenseur et par couche.

## 5. Registre de preuve

| Élément | Statut |
|---|---|
| Script d'audit | IMPLÉMENTÉ (dépôt) |
| Chiffres du tableau | RAPPORTÉS PAR L'UTILISATEUR ; non reproduits |
| PSI_Q comme prédicteur E4 | NON VALIDÉ |
| Apport indépendant de r_eff | NON DÉMONTRÉ |
| CREST | NON VALIDÉ |
| Généralisation LLM | NON TESTÉE |

Un script présent ou un smoke test réussi ne constitue pas une validation scientifique.

## 6. Reproduction après correction des seeds — exécution locale de contrôle

Une exécution locale indépendante de la campagne corrigée (84 matrices, seeds entiers fixes, contrôle orthogonal rectangulaire corrigé) a donné :

| Mesure | Résultat recalculé |
|---|---:|
| Spearman(PSI_Q,E4) | -0.19296 |
| Spearman(Z,E4) | -0.20750 |
| Spearman(r_eff,E4) | +0.26096 |
| Spearman(PSI_Q,Z) | +0.99648 |
| Spearman(E4,E8) | +0.98515 |
| Médiane E8/E4 | 0.05515 |
| E8/E4 min–max | [0.05472, 0.11046] |

Ces chiffres sont ceux de la version corrigée, et non ceux du premier run soumis. Ils confirment qualitativement la quasi-redondance PSI_Q/Z et l'absence de signal utile de PSI_Q sur E4 dans cet ensemble. Ils ne constituent pas une validation externe ni une validation fonctionnelle LLM.

### Correction sur la plage de codes INT4

Le mode historique utilise une échelle max-abs divisée par qmax. Après cette mise à l'échelle, le code arrondi ne peut pas atteindre -qmax-1 : la borne supplémentaire est donc inactive. Le mode `--symmetric-codes` produit les mêmes valeurs avec cette règle d'échelle. Les deux modes ne constituent pas deux expériences distinctes dans l'implémentation actuelle. Un véritable quantificateur asymétrique doit utiliser une règle d'échelle et/ou un zéro-point cohérent avec sa plage de codes.

### Tests unitaires ajoutés

`tests/test_psi_quantization_audit.py` vérifie :
- la reproductibilité des seeds ;
- les contrôles orthogonaux rectangulaires ;
- l'équivalence actuelle des deux bornes INT4 ;
- la finitude des erreurs et des scores ;
- la stabilité de la campagne de 84 matrices.

La CI doit confirmer l'exécution de ces tests. Le résultat CI reste en attente tant que le workflow GitHub Actions n'a pas terminé.

## 7. Contrôle fonctionnel synthétique sur activations — 84 couches linéaires

Script : [`scripts/psi_functional_quantization_audit.py`](../scripts/psi_functional_quantization_audit.py).

Une campagne locale de contrôle a réutilisé les 84 matrices corrigées. Pour chaque matrice, elle a mesuré :

[
E_X=\frac{\|XW-XQ_4(W)\|_F}{\|XW\|_F}
]

Trois distributions d'entrée ont été testées : gaussienne isotrope, clairsemée (5 % de valeurs actives) et corrélée de rang 16 avec un faible bruit isotrope.

Résultats de Spearman rapportés par l'exécution locale :

| Cible | PSI_Q | Z | r_eff | E4 |
|---|---:|---:|---:|---:|
| E4 poids | -0.1930 | -0.2075 | +0.2610 | +1.000 |
| E_X gaussienne | -0.1913 | -0.2056 | +0.2568 | +0.9918 |
| E_X clairsemée | -0.1908 | -0.2060 | +0.2698 | +0.9750 |
| E_X corrélée | -0.1576 | -0.1720 | +0.1876 | +0.7725 |

Pearson entre E4 et E_X : gaussienne +0.99997 ; clairsemée +0.99984 ; corrélée +0.99644.

Interprétation :
- Dans ce contrôle linéaire synthétique, PSI_Q ne prédit pas mieux l'erreur fonctionnelle.
- L'erreur de poids est un très bon proxy pour les deux distributions isotrope et clairsemée testées.
- La distribution corrélée réduit le classement E4/E_X à Spearman 0.7725 : la distribution des activations change donc le classement de façon non négligeable.
- Ce résultat ne teste ni les interactions entre couches, ni les résidus, ni les logits d'un Transformer. Il ne valide pas FID ni (S_l).

Reproduction : lancer `python scripts/psi_functional_quantization_audit.py --out results/psi_functional_audit`. Les valeurs ci-dessus sont un contrôle local synthétique ; la CI doit confirmer le smoke test du script et des tests unitaires.
