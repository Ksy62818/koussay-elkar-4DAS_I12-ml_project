"""Fonctions modulaires du pipeline ML (prediction du churn)."""

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler


def prepare_data(data_path="Churn_Modelling.csv", scaler_path="scaler.joblib"):
    """Charge le CSV, nettoie, encode, decoupe (80/20) et normalise."""
    data = pd.read_csv(data_path)
    data = data.drop(["Surname", "Geography"], axis=1)
    data = data.dropna()
    encoder = LabelEncoder()
    data["Gender"] = encoder.fit_transform(data["Gender"])
    X = data.drop(["Exited", "RowNumber", "CustomerId"], axis=1)
    y = data["Exited"]
    x_train, x_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=1
    )
    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_test_scaled = scaler.transform(x_test)
    joblib.dump(scaler, scaler_path)
    return x_train_scaled, x_test_scaled, y_train, y_test


def train_model(x_train, y_train):
    """Entraine un RandomForest (100 arbres) et retourne le modele."""
    model = RandomForestClassifier(n_estimators=100, random_state=1)
    model.fit(x_train, y_train)
    return model


def evaluate_model(model, x_test, y_test):
    """Calcule et affiche l'accuracy du modele sur le jeu de test."""
    y_pred = model.predict(x_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {accuracy}")
    return accuracy


def save_model(model, model_path="model.joblib"):
    """Sauvegarde le modele entraine avec joblib."""
    joblib.dump(model, model_path)
    print(f"Model saved to {model_path}")


def load_model(model_path="model.joblib"):
    """Charge un modele sauvegarde."""
    model = joblib.load(model_path)
    print(f"Model loaded from {model_path}")
    return model


def predict(features, model_path="model.joblib"):
    """Charge le modele et predit la classe de chaque ligne de features."""
    model = load_model(model_path)
    return model.predict(features)
