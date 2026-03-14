import numpy as np
from numpy import random
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix

df = pd.read_csv("titanic.csv")

df["FamilySize"] = df["Siblings/Spouses Aboard"] + df["Parents/Children Aboard"] + 1
x = df[["Pclass", "Sex", "Age", "Siblings/Spouses Aboard", "Parents/Children Aboard", "Fare", "FamilySize"]].copy()
y = df["Survived"]

x = pd.get_dummies(x, columns=["Sex"], drop_first=True)

model = LogisticRegression(max_iter=1000, class_weight="balanced")

predictions = cross_val_predict(model, x, y, cv=10)

accuracy = accuracy_score(y, predictions)
print("Cross-validated accuracy:", accuracy)

cm = confusion_matrix(y, predictions)

sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Cross-Validated Confusion Matrix")
plt.show()