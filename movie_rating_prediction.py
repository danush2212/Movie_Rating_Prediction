import pandas as pd
import numpy as np
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Create model folder
os.makedirs("model", exist_ok=True)

# Load Dataset
df = pd.read_csv("IMDb Movies India.csv", encoding="latin1")

print("Dataset Loaded Successfully")
print("Dataset Shape:", df.shape)

# Remove missing ratings
df = df.dropna(subset=["Rating"])

# Data Cleaning
df["Year"] = df["Year"].astype(str).str.extract(r"(\d{4})")
df["Year"] = pd.to_numeric(df["Year"], errors="coerce")

df["Duration"] = df["Duration"].astype(str).str.extract(r"(\d+)")
df["Duration"] = pd.to_numeric(df["Duration"], errors="coerce")

df["Votes"] = df["Votes"].astype(str).str.replace(",", "")
df["Votes"] = pd.to_numeric(df["Votes"], errors="coerce")

# Features
features = [
    "Genre",
    "Director",
    "Actor 1",
    "Actor 2",
    "Actor 3",
    "Year",
    "Duration",
    "Votes"
]

X = df[features]
y = df["Rating"]

# Preprocessing
categorical_features = [
    "Genre",
    "Director",
    "Actor 1",
    "Actor 2",
    "Actor 3"
]

numerical_features = [
    "Year",
    "Duration",
    "Votes"
]

preprocessor = ColumnTransformer(
    transformers=[
        (
            "cat",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore"))
            ]),
            categorical_features
        ),
        (
            "num",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median"))
            ]),
            numerical_features
        )
    ]
)

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Faster Random Forest
model = Pipeline([
    ("preprocessor", preprocessor),
    ("regressor", RandomForestRegressor(
        n_estimators=20,
        max_depth=10,
        n_jobs=-1,
        random_state=42
    ))
])

print("\nTraining Model...")
model.fit(X_train, y_train)
print("Training Completed!")

# Prediction
predictions = model.predict(X_test)

# Evaluation
mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))
r2 = r2_score(y_test, predictions)

print("\n========== MODEL PERFORMANCE ==========")
print("Mean Absolute Error :", round(mae, 3))
print("Root Mean Squared Error :", round(rmse, 3))
print("R² Score :", round(r2, 3))

# Save Model
joblib.dump(model, "model/movie_rating_model.pkl")

print("\nModel Saved Successfully!")
print("Location: model/movie_rating_model.pkl")

