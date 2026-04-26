# ============================================================
# PARTIE I — ÉTAPE 1 : Préparation des données
# Wine Quality Dataset
# ============================================================

import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def charger_donnees():
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-red.csv"
    df = pd.read_csv(url, sep=';')

    print("=== Aperçu du dataset ===")
    print(df.head())
    print(f"\nDimensions : {df.shape}")
    print(f"\nDistribution des classes :\n{df['quality'].value_counts().sort_index()}")
    print(f"\nValeurs manquantes :\n{df.isnull().sum()}")

    return df

def preparer_donnees(df, batch_size=64):
    # Séparation features / cible
    X = df.drop('quality', axis=1).values
    y = df['quality'].values

    # Classification binaire : bon vin (1) si qualité >= 6
    y = (y >= 6).astype(int)
    print(f"\nClasse 0 (mauvais) : {(y == 0).sum()} exemples")
    print(f"Classe 1 (bon)     : {(y == 1).sum()} exemples")

    # Normalisation
    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    # Split train / val / test : 70% / 15% / 15%
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
    )

    print(f"\nTrain : {X_train.shape[0]} exemples")
    print(f"Val   : {X_val.shape[0]} exemples")
    print(f"Test  : {X_test.shape[0]} exemples")

    # Conversion en tenseurs PyTorch
    def to_tensors(X, y):
        return (
            torch.tensor(X, dtype=torch.float32),
            torch.tensor(y, dtype=torch.long)
        )

    X_train_t, y_train_t = to_tensors(X_train, y_train)
    X_val_t,   y_val_t   = to_tensors(X_val,   y_val)
    X_test_t,  y_test_t  = to_tensors(X_test,  y_test)

    # DataLoaders
    train_loader = DataLoader(
        TensorDataset(X_train_t, y_train_t),
        batch_size=batch_size, shuffle=True
    )
    val_loader = DataLoader(
        TensorDataset(X_val_t, y_val_t),
        batch_size=batch_size
    )
    test_loader = DataLoader(
        TensorDataset(X_test_t, y_test_t),
        batch_size=batch_size
    )

    return train_loader, val_loader, test_loader, scaler


if __name__ == "__main__":
    df = charger_donnees()
    train_loader, val_loader, test_loader, scaler = preparer_donnees(df)
    print("\nDonnées prêtes !")