# 🫀 Classification des maladies cardiaques avec le Machine Learning

## 📌 Présentation

Ce projet est un travail pratique de **Machine Learning classique** réalisé dans le cadre de mon entraînement en intelligence artificielle et de ma préparation à l'entrée en master.

L'objectif est de construire un modèle capable de **prédire la présence ou l'absence d'une maladie cardiaque** à partir de différentes caractéristiques médicales des patients.

Le projet met en pratique plusieurs étapes classiques d'un projet de Machine Learning :

* exploration et préparation des données ;
* séparation des données d'entraînement et de test ;
* traitement des valeurs manquantes ;
* normalisation des variables numériques ;
* encodage des variables catégorielles ;
* comparaison de plusieurs algorithmes ;
* validation croisée ;
* optimisation des hyperparamètres ;
* évaluation du modèle ;
* sauvegarde du modèle entraîné.

---

## 🎯 Objectif

Le problème est formulé comme une **classification binaire** :

```text
0 → Absence de maladie cardiaque
1 → Présence d'une maladie cardiaque
```

Le modèle doit donc apprendre à déterminer la classe d'un patient à partir de ses caractéristiques.

---

## 📊 Données

Le dataset utilisé provient d'une compétition Kaggle sur la prédiction des maladies cardiaques.

Le dataset original contient plus de **60 000 observations** et plusieurs variables.

Pour les expérimentations présentées dans ce projet, un échantillon de **5 000 observations** a été utilisé afin de faciliter les expérimentations et les comparaisons entre les différents modèles.

Les données brutes ne sont pas incluses dans ce repository.

Elles sont ignorées par Git grâce au fichier :

```text
.gitignore
```

---

## 🧹 Prétraitement des données

Le prétraitement est réalisé avec `scikit-learn` à l'aide d'un `ColumnTransformer`.

### Variables numériques

Les variables numériques sont traitées avec :

```text
SimpleImputer(strategy="median")
        ↓
StandardScaler()
```

Les valeurs manquantes sont remplacées par la médiane puis les variables sont standardisées.

### Variables catégorielles

Les variables catégorielles sont traitées avec :

```text
SimpleImputer(strategy="most_frequent")
        ↓
OneHotEncoder(handle_unknown="ignore")
```

Les valeurs manquantes sont remplacées par la modalité la plus fréquente puis les variables catégorielles sont transformées en variables numériques.

---

## 🤖 Modèles testés

Plusieurs algorithmes de Machine Learning classique ont été comparés :

* K-Nearest Neighbors (KNN)
* SGD Classifier
* Decision Tree
* Random Forest

La comparaison est réalisée avec une **validation croisée à 5 plis (`cv=5`)** et le **score F1**.

---

## 📈 Comparaison des modèles

Les résultats obtenus sur l'échantillon utilisé sont approximativement :

| Modèle        | Score F1 moyen |
| ------------- | -------------: |
| KNN           |        0.86500 |
| SGD           |        0.86975 |
| Decision Tree |        0.82275 |
| Random Forest |    **0.87600** |

Le **Random Forest** obtient le meilleur score moyen dans cette expérimentation.

### Comparaison graphique

![Comparaison des modèles](img/model_comparison.png)

---

## 📈 Learning Curve

Une learning curve a été utilisée afin d'étudier l'évolution des performances du Random Forest en fonction de la quantité de données d'entraînement.

Elle permet notamment d'observer si l'ajout de données pourrait améliorer les performances du modèle.

![Learning Curve](img/learning_curve.png)

---

## 🔧 Optimisation des hyperparamètres

Après la comparaison initiale des modèles, le Random Forest a été sélectionné pour une optimisation avec `GridSearchCV`.

Les hyperparamètres étudiés sont notamment :

```text
n_estimators
max_depth
min_samples_leaf
criterion
```

La recherche est réalisée avec une validation croisée à 5 plis.

Le score utilisé pour sélectionner le meilleur modèle est le **F1-score**.

---

## 📊 Évaluation finale

Le modèle optimisé est évalué sur un jeu de test indépendant.

Les métriques utilisées comprennent :

* accuracy ;
* precision ;
* recall ;
* F1-score ;
* matrice de confusion.

### Matrice de confusion

![Matrice de confusion](img/confusion_matrix.png)

---

## 💾 Sauvegarde du modèle

Le pipeline contenant le prétraitement et le modèle entraîné peut être sauvegardé avec `joblib`.

Cette approche permet de conserver :

```text
Prétraitement
      +
Modèle
```

dans un seul pipeline.

Le modèle sauvegardé peut ensuite être chargé afin d'effectuer de nouvelles prédictions sans refaire manuellement toutes les étapes de prétraitement.

---

## 📁 Structure du projet

```text
heart-disease-classification/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── img/
│   ├── confusion_matrix.png
│   ├── learning_curve.png
│   └── model_comparison.png
│
├── models/
│   └── sauvegardement.py
│
├── notebooks/
│   └── heart_disease_classification.ipynb
│
├── src/
│   ├── heart_disease_classification.py
│   ├── learning_curve.py
│   └── model_comparaison.py
│
├── .gitignore
├── README.md
└── requirements.txt
```

---

## ⚙️ Installation

Cloner le repository :

```bash
git clone https://github.com/AlfouDiallo99/heart-disease-classification.git
```

Entrer dans le projet :

```bash
cd heart-disease-classification
```

Installer les dépendances :

```bash
pip install -r requirements.txt
```

---

## 🚀 Exécution

Les différents scripts sont disponibles dans le dossier `src/`.

### Comparaison des modèles

```bash
python src/model_comparaison.py
```

### Learning Curve

```bash
python src/learning_curve.py
```

### Entraînement et optimisation du Random Forest

```bash
python src/heart_disease_classification.py
```

---

## 🛠️ Technologies utilisées

* Python
* NumPy
* Pandas
* Matplotlib
* Scikit-learn
* Joblib
* Jupyter Notebook

---

## 📚 Objectif pédagogique

Ce projet a principalement un objectif pédagogique.

Il me permet de consolider mes connaissances en **Machine Learning classique**, notamment :

* preprocessing ;
* pipelines ;
* classification ;
* validation croisée ;
* sélection de modèles ;
* optimisation des hyperparamètres ;
* évaluation des performances ;
* interprétation des résultats.

Ce travail constitue également une étape de préparation à une poursuite d'études en **intelligence artificielle et data science**.
j'ai travailé surtout avec une database de kaggle pour une compétition lance par eux
