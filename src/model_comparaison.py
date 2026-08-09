import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.compose import ColumnTransformer, make_column_selector

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import SGDClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier


# ============================================================
# 1. Chargement des données
# ============================================================

data = pd.read_csv("../data/raw/train(1).csv")


# ============================================================
# 2. Échantillonnage
# ============================================================
# Le dataset original contient plus de 60 000 lignes.
# Pour les expérimentations, nous utilisons un échantillon
# de 5 000 observations.

data = data.sample(
    n=5000,
    random_state=42
)


# ============================================================
# 3. Séparation des variables
# ============================================================

X = data.drop(
    [
        "Heart Disease",
        "id",
        "FBS over 120",
        "EKG results"
    ],
    axis=1
)

y = (data["Heart Disease"] == "Presence").astype(int)


print("Classes :", y.unique())
print("Nombre d'observations :", len(data))
print("Nombre de variables :", X.shape[1])


# ============================================================
# 4. Prétraitement
# ============================================================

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
        (
            "num",
            numerical_pipeline,
            make_column_selector(dtype_include="number")
        ),

        (
            "cat",
            categorical_pipeline,
            make_column_selector(dtype_include="object")
        )
    ]
)


# ============================================================
# 5. Séparation Train / Test
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# ============================================================
# 6. Définition des modèles
# ============================================================

models = {

    "KNN": KNeighborsClassifier(
        n_neighbors=5
    ),

    "SGD": SGDClassifier(
        random_state=42
    ),

    "Tree": DecisionTreeClassifier(
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        random_state=42
    )
}


# ============================================================
# 7. Évaluation par validation croisée
# ============================================================

results = {}


for name, classifier in models.items():

    model = make_pipeline(
        preprocessor,
        classifier
    )

    scores = cross_val_score(
        model,
        X_train,
        y_train,
        cv=5,
        scoring="f1",
        n_jobs=-1
    )

    mean_score = scores.mean()

    results[name] = mean_score

    print(
        f"Le modèle {name} a un score moyen de : "
        f"{mean_score:.5f}"
    )


# ============================================================
# 8. Recherche du meilleur modèle
# ============================================================

best_model_name = max(
    results,
    key=results.get
)

best_score = results[best_model_name]


print("\n" + "=" * 60)

print("MEILLEUR MODÈLE")
print("=" * 60)

print(
    f"Modèle : {best_model_name}"
)

print(
    f"Score moyen : {best_score:.5f}"
)


# ============================================================
# 9. Graphique de comparaison
# ============================================================

plt.figure(figsize=(9, 6))

bars = plt.bar(
    results.keys(),
    results.values()
)


plt.title(
    "Comparaison des modèles de classification"
)

plt.xlabel(
    "Modèles"
)

plt.ylabel(
    "Score moyen (F1)"
)

plt.ylim(
    0,
    1
)


# ============================================================
# 10. Affichage des scores sur les barres
# ============================================================

for bar, score in zip(bars,results.values()):

  plt.text(bar.get_x() + bar.get_width() / 2,score + 0.01,f"{score:.4f}",ha="center")
  plt.grid(axis="y",alpha=0.3)
print("="*50)
# 11. Sauvegarde du graphique
print("#"*50)

plt.savefig( "../img/model_comparison.png", dpi=300,bbox_inches="tight")
plt.show()
