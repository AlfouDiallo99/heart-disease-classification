import pandas as pd
import joblib
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# ===============================
# Chargement des données
# ===============================

data = pd.read_csv("../data/raw/train(1).csv")

# ===============================
# Séparation X et y
# ===============================

X = data.drop(
    ["Heart Disease", "id", "FBS over 120", "EKG results"],
    axis=1
)

y = (data["Heart Disease"] == "Presence").astype(int)

# ===============================
# Prétraitement
# ===============================

numerical_pipeline = make_pipeline(
    SimpleImputer(strategy="median"),
    StandardScaler()
)

categorical_pipeline = make_pipeline(
    SimpleImputer(strategy="most_frequent"),
    OneHotEncoder(handle_unknown="ignore")
)

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numerical_pipeline,
         make_column_selector(dtype_include="number")),

        ("cat", categorical_pipeline,
         make_column_selector(dtype_include="object"))
    ]
)

# ===============================
# Découpage Train/Test
# ===============================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ===============================
# Pipeline
# ===============================

model = make_pipeline(
    preprocessor,
    RandomForestClassifier(random_state=0)
)

# ===============================
# GridSearchCV
# ===============================

param_grid = {

    "randomforestclassifier__n_estimators": [100, 200],

    "randomforestclassifier__max_depth": [5, 10, None],

    "randomforestclassifier__min_samples_leaf": [1, 5],

    "randomforestclassifier__criterion": [
        "gini",
        "entropy"
    ]
}

grid = GridSearchCV(
    estimator=model,
    param_grid=param_grid,
    cv=5,
    scoring="f1",
    n_jobs=-1
)

# ===============================
# Entraînement
# ===============================

grid.fit(X_train, y_train)

# ===============================
# Meilleur modèle
# ===============================

best_model = grid.best_estimator_

# Sauvegarde du meilleur pipeline
joblib.dump(best_model, "../models/random_forest.pkl")

# Sauvegarde du GridSearchCV (optionnel)
joblib.dump(grid, "../models/gridsearch_random_forest.pkl")

# ===============================
# Prédictions
# ===============================

y_pred = best_model.predict(X_test)

# ===============================
# Evaluation
# ===============================

print("=" * 50)
print("MEILLEURS PARAMÈTRES")
print(grid.best_params_)

print("\nMeilleur score CV :")
print(grid.best_score_)

print("\nScore sur le jeu de test :")
print(best_model.score(X_test, y_test))

print("\nRapport de classification :")
print(classification_report(y_test, y_pred))

# ===============================
# Matrice de confusion
# ===============================

cm = confusion_matrix(y_test, y_pred)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm
)

disp.plot(cmap="Blues")

plt.show()