# ============================================================
# PARTIE I — ÉTAPES 3-4-5-6
# Initialisation, entraînement, sauvegarde, évaluation
# ============================================================

from pathlib import Path
import torch
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from torch import nn
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)

from mlp_preparation import charger_donnees, preparer_donnees
from mlp_modele import MonMLP, construire_mlp_sequential, inspecter_modele

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
MODELES_DIR = SCRIPT_DIR / "modeles_sauvegardes"
OUTPUTS_DIR = PROJECT_DIR / "outputs"

MODELES_DIR.mkdir(exist_ok=True)
OUTPUTS_DIR.mkdir(exist_ok=True)


# ============================================================
# ÉTAPE 3 : INITIALISATIONS
# ============================================================

def init_gaussienne(module):
    """Poids tirés d'une gaussienne centrée, petite variance."""
    if isinstance(module, nn.Linear):
        nn.init.normal_(module.weight, mean=0, std=0.01)
        nn.init.zeros_(module.bias)

def init_constante(module):
    """Tous les poids identiques — problème de symétrie."""
    if isinstance(module, nn.Linear):
        nn.init.constant_(module.weight, 1.0)
        nn.init.zeros_(module.bias)

def init_xavier(module):
    """Xavier : stabilise la variance selon le nb de neurones."""
    if isinstance(module, nn.Linear):
        nn.init.xavier_uniform_(module.weight)
        nn.init.zeros_(module.bias)

INITIALISATIONS = {
    "Gaussienne" : init_gaussienne,
    "Constante"  : init_constante,
    "Xavier"     : init_xavier,
}


# ============================================================
# ÉTAPE 4 : ENTRAÎNEMENT
# ============================================================

def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss, correct, total = 0, 0, 0

    for X_batch, y_batch in loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)

        predictions = model(X_batch)
        loss = criterion(predictions, y_batch)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        correct    += (predictions.argmax(dim=1) == y_batch).sum().item()
        total      += y_batch.size(0)

    return total_loss / len(loader), correct / total


def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0, 0, 0

    with torch.no_grad():
        for X_batch, y_batch in loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)

            predictions = model(X_batch)
            loss = criterion(predictions, y_batch)

            total_loss += loss.item()
            correct    += (predictions.argmax(dim=1) == y_batch).sum().item()
            total      += y_batch.size(0)

    return total_loss / len(loader), correct / total


def entrainer(model, train_loader, val_loader, device,
              n_epochs=50, lr=0.001, nom_modele="modele"):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    historique = {
        "train_loss": [], "val_loss": [],
        "train_acc" : [], "val_acc" : []
    }
    meilleur_val_loss = float('inf')

    for epoch in range(n_epochs):
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        val_loss,   val_acc   = evaluate(model, val_loader, criterion, device)

        historique["train_loss"].append(train_loss)
        historique["val_loss"].append(val_loss)
        historique["train_acc"].append(train_acc)
        historique["val_acc"].append(val_acc)

        # Sauvegarder le meilleur modèle
        if val_loss < meilleur_val_loss:
            meilleur_val_loss = val_loss
            torch.save(
                model.state_dict(),
                MODELES_DIR / f"{nom_modele}_meilleur.params"
            )

        if (epoch + 1) % 10 == 0:
            print(f"  Époque {epoch+1:3d}/{n_epochs} | "
                  f"Train loss: {train_loss:.4f} | Train acc: {train_acc:.3f} | "
                  f"Val loss: {val_loss:.4f} | Val acc: {val_acc:.3f}")

    return historique


# ============================================================
# ÉTAPE 5 : SAUVEGARDE ET RECHARGEMENT
# ============================================================

def sauvegarder_modele(model, chemin):
    torch.save(model.state_dict(), chemin)
    print(f"Modèle sauvegardé : {chemin}")

def recharger_modele(chemin, device):
    model = MonMLP()
    model.load_state_dict(torch.load(chemin, map_location=device))
    model.eval()
    model = model.to(device)
    print(f"Modèle rechargé : {chemin}")
    return model


# ============================================================
# ÉTAPE 6 : ÉVALUATION ET VISUALISATIONS
# ============================================================

def collecter_predictions(model, loader, device):
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for X_batch, y_batch in loader:
            X_batch = X_batch.to(device)
            outputs = model(X_batch)
            preds   = outputs.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(y_batch.numpy())
    return np.array(all_labels), np.array(all_preds)


def afficher_metriques(labels, preds):
    print("\n" + "=" * 50)
    print("RÉSULTATS SUR LE JEU DE TEST")
    print("=" * 50)
    print(f"  Accuracy  : {accuracy_score(labels, preds):.4f}")
    print(f"  Precision : {precision_score(labels, preds):.4f}")
    print(f"  Recall    : {recall_score(labels, preds):.4f}")
    print(f"  F1-score  : {f1_score(labels, preds):.4f}")
    print()
    print(classification_report(labels, preds, target_names=["Mauvais", "Bon"]))


def tracer_courbes(historique, nom=""):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(historique["train_loss"], label="Train loss")
    axes[0].plot(historique["val_loss"],   label="Val loss")
    axes[0].set_title(f"Perte — {nom}")
    axes[0].set_xlabel("Époque")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(True)

    axes[1].plot(historique["train_acc"], label="Train acc")
    axes[1].plot(historique["val_acc"],   label="Val acc")
    axes[1].set_title(f"Accuracy — {nom}")
    axes[1].set_xlabel("Époque")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    axes[1].grid(True)

    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / f"courbes_{nom}.png", dpi=150)
    plt.show()


def tracer_confusion(labels, preds, nom=""):
    cm = confusion_matrix(labels, preds)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=["Mauvais", "Bon"],
                yticklabels=["Mauvais", "Bon"])
    plt.title(f"Matrice de confusion — {nom}")
    plt.xlabel("Prédit")
    plt.ylabel("Réel")
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / f"confusion_{nom}.png", dpi=150)
    plt.show()


def comparer_initialisations(train_loader, val_loader, device, n_epochs=30):
    print("\n=== Comparaison des initialisations (30 époques) ===")
    resultats = {}

    for nom, init_fn in INITIALISATIONS.items():
        print(f"\n--- {nom} ---")
        m = MonMLP().to(device)
        m.apply(init_fn)
        hist = entrainer(m, train_loader, val_loader, device,
                         n_epochs=n_epochs, nom_modele=f"init_{nom}")
        _, val_acc = evaluate(m, val_loader, nn.CrossEntropyLoss(), device)
        resultats[nom] = val_acc
        print(f"  Val accuracy finale : {val_acc:.4f}")

    print("\n=== Résumé ===")
    for nom, acc in sorted(resultats.items(), key=lambda x: -x[1]):
        print(f"  {nom:15s} : {acc:.4f}")

    return resultats


# ============================================================
# SCRIPT PRINCIPAL
# ============================================================

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device : {device}\n")

    # --- Données ---
    df = charger_donnees()
    train_loader, val_loader, test_loader, scaler = preparer_donnees(df)

    # --- Modèle principal (Xavier + classe perso) ---
    print("\n=== Entraînement du modèle principal ===")
    model = MonMLP().to(device)
    model.apply(init_xavier)
    inspecter_modele(model)

    historique = entrainer(
        model, train_loader, val_loader, device,
        n_epochs=50, nom_modele="mlp_principal"
    )

    # --- Sauvegarde finale ---
    sauvegarder_modele(model, MODELES_DIR / "mlp_final.params")

    # --- Rechargement du meilleur modèle ---
    meilleur = recharger_modele(
        MODELES_DIR / "mlp_principal_meilleur.params", device
    )

    # --- Évaluation ---
    labels, preds = collecter_predictions(meilleur, test_loader, device)
    afficher_metriques(labels, preds)
    tracer_courbes(historique, nom="MLP_Xavier")
    tracer_confusion(labels, preds, nom="MLP_Xavier")

    # --- Comparaison des initialisations ---
    comparer_initialisations(train_loader, val_loader, device)