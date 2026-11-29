# ESN / NARMA-10 et spectre conditionnel complet de Lyapunov

## Objectif

Tester si les descripteurs de la matrice du réservoir prédisent la performance NARMA-10 et si Ψ ou Φ apporte une information au-delà du rayon spectral. Calculer en parallèle les N exposants conditionnels de Lyapunov par Benettin-QR et tester si Ψ prédit l'étendue du spectre positif.

Le code est un banc expérimental. Sa présence et ses tests logiciels ne constituent pas une validation scientifique.

## Modèle ESN

\[
x_{t+1}=\tanh(Wx_t+W_{\mathrm{in}}u_t),\qquad
\hat y_{t+1}=w_{\mathrm{out}}^\top[1;x_{t+1}]
\]

W reste fixe. Seul le readout ridge est entraîné. La version actuelle utilise une entrée scalaire, un biais de readout non régularisé, une matrice Win fixée par graine et les mêmes hyperparamètres pour toutes les familles.

## NARMA-10

\[
u_t\sim\mathcal U(0,0.5)
\]

\[
y_{t+1}=0.3y_t+0.05y_t\sum_{i=0}^{9}y_{t-i}
+1.5u_tu_{t-9}+0.1
\]

La cible stockée à l'indice t correspond à y[t+1]. L'implémentation initialise l'historique y à zéro. Washout, entraînement et test sont des séquences indépendantes. La métrique primaire est :

\[
NMSE=\frac{\operatorname{mean}((\hat y-y)^2)}
{\operatorname{var}(y)}
\]

## Familles de matrices

Le générateur couvre gaussienne, orthogonale, symétrique, triangulaire non normale, Jordan, sparse et faible rang + bruit. Chaque matrice est normalisée à un rayon spectral cible. Conserver matrix_id, famille, dimension et seed. La campagne accepte une grille de rayons via --rhos. Exécuter d'abord à rho fixé pour apparier les familles, puis sur plusieurs rayons pour donner au sélecteur rho seul une variation exploitable. La généralisation LODO exige plusieurs exécutions avec plusieurs dimensions.

## Spectre conditionnel complet : Benettin-QR

Pour la trajectoire pilotée :

\[
J_t=D_tW,\qquad D_t=\operatorname{diag}(1-x_{t+1,i}^2)
\]

Initialiser Q orthogonale. À chaque pas :

\[
J_tQ_t=Q_{t+1}R_t
\]

\[
\lambda_i(T)=\frac{1}{T}\sum_{t=1}^{T}\log|R_t(i,i)|
\]

QR est effectué à chaque pas dans la configuration de référence. Les N exposants sont conservés dans le fichier CSV de spectres sous forme de tableau JSON. Les résumés comprennent N+ et fraction positive, somme des exposants positifs, largeur entre exposants positifs extrêmes, participation des exposants positifs, dimension de Kaplan–Yorke, lambda_max et lambda_min.

Le seuil de positivité par défaut est 1e-4. Publier une analyse de sensibilité à ce seuil et à la durée. Les exposants calculés sont conditionnels à la séquence d'entrée ; ils ne sont pas les exposants d'un ESN autonome. La QR à chaque pas évite de confondre intervalle d'orthogonalisation et pas de temps dans la moyenne.

## Comparateurs prédictifs

Les régressions LOFO exploratoires prédisent log(NMSE) :
- M0 : log(rho) seul ;
- M1 : log(rho), Henrici H, log(r_PR) ;
- M2 : log(1+Psi), coefficients historiques verrouillés ;
- M3 : Phi historique, seulement si Z>0 ;
- M4 : descripteurs combinés.

Chaque fold laisse une famille entière de matrices de côté. Les observations répétées d'une même matrice restent ensemble. Cette première comparaison n'est pas une nested CV : la suite doit ajouter nested CV, bootstrap cluster par matrix_id, LOFO/LODO multi-dimensions et contrôle de multiplicité.

Ψ est calculée avec A=2.099, gamma=0.650, beta=0.800 ; Φ utilise lambda=-0.07. Ces coefficients historiques sont des comparateurs verrouillés, non des paramètres validés. Si H=0 alors Z=0 et Φ est indéfinie. Aucun pseudocount n'est ajouté.

## Hypothèses falsifiables

- E1 : les descripteurs spectraux prédisent le NMSE NARMA-10 mieux que rho seul.
- E2 : Ψ améliore la prédiction hors famille par rapport à rho seul et à M1.
- E3 : Φ apporte une information hors famille malgré son domaine partiel.
- E4 : Ψ prédit la fraction, la masse, la largeur et la participation des exposants positifs.
- E5 : les propriétés des Jacobiennes D_t W prédisent mieux les exposants que les descripteurs statiques de W.
- E6 : les relations survivent au changement de dimension, de famille, de graine et d'échelle d'entrée.

Aucune hypothèse n'est acceptée sans résultat hors échantillon et incertitude par matrice.

## Boucles de vérification

1. Vérifier la récurrence NARMA-10 et l'alignement u[t] → y[t+1].
2. Vérifier les dimensions, seeds, rayons et familles.
3. Vérifier les contrôles analytiques QR : I donne 0 ; cI à l'origine donne log|c|.
4. Comparer QR à chaque pas avec des intervalles plus grands sur des trajectoires identiques.
5. Augmenter durée et washout ; vérifier convergence des N exposants.
6. Sensibiliser le nombre d'exposants positifs à la tolérance zéro.
7. Vérifier que toutes les répétitions d'une matrice restent dans le même fold.
8. Comparer M0 à M4 sur LOFO, puis nested CV et bootstrap cluster.
9. Répéter sur plusieurs dimensions (LODO) et rayons spectraux.
10. Archiver CSV bruts, JSON, configuration, commit et versions.
11. Reproduire sur une implémentation indépendante de NARMA-10/ESN.
12. N'annoncer un effet que si son intervalle de confiance exclut l'absence d'effet et si les contrôles de multiplicité sont documentés.

## Exécution

    python scripts/esn_narma10_benchmark.py --out results/esn_narma10 --n 100 --rhos 0.6 0.9 1.1 --seeds 0 1 2
    python -m unittest tests.test_esn_narma10_benchmark -v

Smoke test CI : petite dimension, courtes séquences et peu de matrices. Il valide le logiciel, pas les hypothèses scientifiques.

## Références de protocole

- Jaeger, The Echo State Approach to Analysing and Training Recurrent Neural Networks: https://www.ai.rug.nl/minds/uploads/EchoStatesTechRep.pdf
- Lukoševičius, A Practical Guide to Applying Echo State Networks: https://doi.org/10.1007/978-3-642-35289-8_36
- Benettin et al., Lyapunov Characteristic Exponents for Smooth Dynamical Systems: https://doi.org/10.1007/BF02128236
- Yildiz, Jaeger & Kiebel, Re-visiting the echo state property: https://doi.org/10.1016/j.neunet.2012.07.005


## Prédiction du spectre par les descripteurs

Le résumé JSON contient aussi une comparaison LOFO des cibles spectrales : fraction positive, somme positive, largeur positive, participation positive, dimension de Kaplan–Yorke et lambda_max. Pour chaque cible, les mêmes cinq modèles sont comparés (rho seul, descripteurs, Ψ, Φ, combiné). Les erreurs MAE/RMSE et R² sont calculées sur la famille laissée de côté. Les folds insuffisants restent explicitement marqués.

La largeur positive est définie comme max(lambda_i > tol) - min(lambda_i > tol), et vaut zéro si aucun exposant ne dépasse la tolérance. Ce choix doit être accompagné de la fraction positive et de la somme positive ; il ne décrit pas à lui seul toute la forme du spectre.
