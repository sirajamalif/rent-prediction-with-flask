import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
import pickle
import os
import numpy as np

df = pd.read_csv("House_Rent_Dataset - House_Rent_Dataset.csv")

X = df[["Size"]].values
y = df["Rent"].values

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

lr = LinearRegression()
rf = RandomForestRegressor(n_estimators=100, random_state=42)

for name, model in [("LinearRegression", lr), ("RandomForest", rf)]:
    scores = cross_val_score(model, X_train, y_train, cv=5, scoring="r2")
    print(f"{name} CV R2 mean: {scores.mean():.4f}")

best_model = lr
best_model.fit(X_train, y_train)

os.makedirs("model", exist_ok=True)
with open("model/model.pkl", "wb") as f:
    pickle.dump(best_model, f)

print("Model saved to model/model.pkl")
