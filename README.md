# Machine learning from scratch (NumPy)

Deux algorithmes classiques de machine learning programmés avec NumPy seul, sans scikit-learn ni PyTorch. Projets du cours de machine learning FIN414, en 4ᵉ année à l'ECE Paris (majeure Finance).

| Dossier | Algorithme | Données |
|---|---|---|
| [`pca/`](pca) | Analyse en composantes principales (ACP) | Pima Indians Diabetes, 768 patients |
| [`neural_network/`](neural_network) | Réseau de neurones à une couche cachée | Défauts de paiement par carte de crédit à Taïwan, 30 000 clients |

## 1. ACP : de 8 dimensions à 2

`pca/pca_pima.py` traite séparément les patients diabétiques et non diabétiques :

1. les zéros impossibles (glucose, tension, épaisseur de peau, insuline, IMC) sont remplacés par la moyenne du groupe ;
2. les données sont centrées ;
3. la matrice de covariance est calculée puis diagonalisée (`np.linalg.eigh`) ;
4. les données sont projetées sur les deux premières composantes, puis reconstruites.

| | Diabétiques (268) | Non diabétiques (500) |
|---|---|---|
| Composante 1 | 88 % | 87 % |
| Composante 2 | 8 % | 8 % |
| **Variance gardée en 2D** | **96 %** | **94 %** |

![Résultats de l'ACP](pca/pca_results.png)

**À savoir pour lire ces chiffres :**

- Les variables sont centrées mais pas réduites. L'insuline, qui a de loin la plus grande variance, domine donc la composante 1.
- L'insuline manque pour 138 diabétiques et 236 non diabétiques. Ces patients reçoivent tous la même valeur moyenne, d'où les lignes de points presque verticales sur les graphiques.

## 2. Réseau de neurones : prédire un défaut de paiement

`neural_network/ffnn_credit.py` entraîne un réseau 23 → 10 → 2 avec activations sigmoïdes. La propagation avant, la rétropropagation et la descente de gradient sont programmées directement, sans bibliothèque de machine learning.

- 80 % des clients servent à l'entraînement (24 000), 20 % au test (6 000).
- La moyenne et l'écart-type de la normalisation viennent de l'entraînement seulement, pour ne pas faire fuiter d'information du test.
- L'entraînement s'arrête quand l'erreur varie de moins de 0,05 entre deux itérations, ici après 1 315 itérations.

| Métrique (test) | Réseau | Toujours répondre « pas de défaut » |
|---|---|---|
| Accuracy | **81,4 %** | 77,5 % |
| Precision | 66,4 % | – |
| Recall | 35,5 % | 0 % |
| F1-score | 46,3 % | – |

![Résultats du réseau de neurones](neural_network/ffnn_credit_results.png)

**Limite principale :** le réseau ne repère qu'environ un défaut sur trois (480 sur 1 352). Les classes sont déséquilibrées (22 % de défauts), donc l'accuracy seule donne une image trop flatteuse. Pistes : baisser le seuil de décision ou donner plus de poids aux défauts pendant l'entraînement.

## Lancer les scripts

```bash
pip install -r requirements.txt
```

Les données ne sont pas incluses. Il faut les télécharger :

- **ACP** : [Pima Indians Diabetes](https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database), fichier `diabetes.csv`.
- **Réseau** : [Default of Credit Card Clients](https://www.kaggle.com/datasets/uciml/default-of-credit-card-clients-dataset), à placer dans `neural_network/UCI_Credit_Card.csv`.

Le script de l'ACP attend un fichier `pca/diabetes.txt` séparé par des tabulations. Pour convertir `diabetes.csv` :

```bash
python -c "import pandas as pd; pd.read_csv('diabetes.csv').to_csv('pca/diabetes.txt', sep='\t', index=False)"
```

Puis :

```bash
cd pca && python pca_pima.py
cd ../neural_network && python ffnn_credit.py
```

---
Evan Gotlieb. Code de novembre 2026, mis en ligne en décembre 2026.
