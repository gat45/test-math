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
