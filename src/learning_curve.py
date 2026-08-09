import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split, learning_curve
from sklearn.pipeline import make_pipeline
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier


# ============================================================
# 1. Chargement des données
# ============================================================

data = pd.read_csv("../data/raw/train(1).csv")


# ============================================================
# 2. Échantillonnage
# ============================================================

data = data.sample(n=5000,random_state=42)


# ============================================================
# 3. Séparation X / y
# ============================================================

X=data.drop(["Heart Disease","id","FBS over 120","EKG results"],axis=1)

y=(data["Heart Disease"] == "Presence").astype(int)


# ============================================================
# 4. Prétraitement
# ============================================================

numerical_pipeline = make_pipeline(SimpleImputer(strategy="median"),StandardScaler())
categorical_pipeline = make_pipeline(SimpleImputer(strategy="most_frequent"),OneHotEncoder(handle_unknown="ignore"))
preprocessor = ColumnTransformer(transformers=[("num",numerical_pipeline,make_column_selector(dtype_include="number")),("cat",categorical_pipeline,make_column_selector(dtype_include="object"))])


# ============================================================
# 5. Modèle
# ============================================================

model = make_pipeline(preprocessor,RandomForestClassifier(random_state=42))


# ============================================================
# 6. Learning Curve
# ============================================================
train_sizes, train_scores, validation_scores = learning_curve(model,X,y,cv=5,scoring="f1",train_sizes=np.linspace(0.1,0.9,9),n_jobs=-1)

# ============================================================
# 7. Moyenne des scores
# ============================================================

train_mean = train_scores.mean(axis=1)

validation_mean = validation_scores.mean(axis=1)


# ============================================================
# 8. Affichage
# ============================================================

plt.figure(figsize=(9, 6))
plt.plot(train_sizes,train_mean,marker="o",label="Score entraînement")
plt.plot(train_sizes,validation_mean,marker="o",label="Score validation")
plt.xlabel("Nombre d'échantillons d'entraînement")
plt.ylabel("Score F1")
plt.title("Learning Curve - Random Forest")
plt.legend()
plt.grid(alpha=0.3)


# ============================================================
# 9. Sauvegarde
# ============================================================
plt.savefig("../img/learning_curve.png",dpi=300,bbox_inches="tight")
plt.show()

