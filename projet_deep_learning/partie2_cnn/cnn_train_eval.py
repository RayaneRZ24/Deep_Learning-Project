# ============================================================
# PARTIE II — FICHIER 3 : Entraînement, évaluation, comparaisons
# ============================================================

from pathlib import Path
import torch
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from torch import nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix
)

from cnn_lenet import LeNet, LeNetAmeliore, MLPImage
from cnn_operations import (
    visualiser_noyaux_et_featuremaps,
    comparer_avec_pytorch,
    demo_detection_contours,
    apprendre_noyau
)

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
DATA_DIR = PROJECT_DIR / "data"
MODELES_DIR = SCRIPT_DIR / "modeles_sauvegardes"
OUTPUTS_DIR = PROJECT_DIR / "outputs_p2"

DATA_DIR.mkdir(exist_ok=True)
MODELES_DIR.mkdir(exist_ok=True)
OUTPUTS_DIR.mkdir(exist_ok=True)


# ============================================================
# CHARGEMENT DES DONNÉES MNIST
# ============================================================

def charger_mnist(batch_size=128):
    """
    Télécharge et prépare MNIST.
    Images 28x28 niveaux de gris, 10 classes (chiffres 0-9).
    """
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    train_dataset = datasets.MNIST(
        root=str(DATA_DIR / "mnist"), train=True,
        download=True, transform=transform
    )
    test_dataset = datasets.MNIST(
        root=str(DATA_DIR / "mnist"), train=False,
        download=True, transform=transform
    )

    # Séparer 10% du train en validation
    n_val = int(0.1 * len(train_dataset))
    n_train = len(train_dataset) - n_val
    train_set, val_set = torch.utils.data.random_split(
        train_dataset, [n_train, n_val]
    )

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    val_loader   = DataLoader(val_set,   batch_size=batch_size)
    test_loader  = DataLoader(test_dataset, batch_size=batch_size)

    print(f"Train : {len(train_set):,} images")
    print(f"Val   : {len(val_set):,} images")
    print(f"Test  : {len(test_dataset):,} images")
    print(f"Classes : {train_dataset.classes}")

    return train_loader, val_loader, test_loader, train_dataset


# ============================================================
# BOUCLE D'ENTRAÎNEMENT
# ============================================================

def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss, correct, total = 0, 0, 0
    for X, y in loader:
        X, y = X.to(device), y.to(device)
        pred = model(X)
        loss = criterion(pred, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        correct    += (pred.argmax(1) == y).sum().item()
        total      += y.size(0)
    return total_loss / len(loader), correct / total


def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0, 0, 0
    with torch.no_grad():
        for X, y in loader:
            X, y = X.to(device), y.to(device)
            pred = model(X)
            loss = criterion(pred, y)
            total_loss += loss.item()
            correct    += (pred.argmax(1) == y).sum().item()
            total      += y.size(0)
    return total_loss / len(loader), correct / total


def entrainer(model, train_loader, val_loader, device,
              n_epochs=10, lr=0.001, nom="modele"):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    historique = {
        "train_loss": [], "val_loss": [],
        "train_acc" : [], "val_acc" : []
    }
    meilleur_val_loss = float('inf')

    for epoch in range(n_epochs):
        tl, ta = train_epoch(model, train_loader, criterion, optimizer, device)
        vl, va = evaluate(model, val_loader, criterion, device)

        historique["train_loss"].append(tl)
        historique["val_loss"].append(vl)
        historique["train_acc"].append(ta)
        historique["val_acc"].append(va)

        if vl < meilleur_val_loss:
            meilleur_val_loss = vl
            torch.save(model.state_dict(),
                       MODELES_DIR / f"{nom}_meilleur.params")

        print(f"  Époque {epoch+1:2d}/{n_epochs} | "
              f"Train loss: {tl:.4f} | Train acc: {ta:.4f} | "
              f"Val loss: {vl:.4f} | Val acc: {va:.4f}")

    return historique


# ============================================================
# ÉVALUATION FINALE
# ============================================================

def collecter_predictions(model, loader, device):
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for X, y in loader:
            X = X.to(device)
            preds = model(X).argmax(1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(y.numpy())
    return np.array(all_labels), np.array(all_preds)


def afficher_metriques(labels, preds, classes):
    print("\n" + "=" * 55)
    print("RÉSULTATS SUR LE JEU DE TEST")
    print("=" * 55)
    print(f"  Accuracy : {accuracy_score(labels, preds):.4f}")
    print()
    print(classification_report(labels, preds, target_names=classes))


# ============================================================
# VISUALISATIONS
# ============================================================

def tracer_courbes(historiques, noms):
    """Trace les courbes de plusieurs modèles sur le même graphe."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for hist, nom in zip(historiques, noms):
        axes[0].plot(hist["train_loss"], label=f"{nom} train")
        axes[0].plot(hist["val_loss"],   label=f"{nom} val", linestyle='--')
        axes[1].plot(hist["train_acc"],  label=f"{nom} train")
        axes[1].plot(hist["val_acc"],    label=f"{nom} val", linestyle='--')

    axes[0].set_title("Perte")
    axes[0].set_xlabel("Époque")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(True)

    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Époque")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    axes[1].grid(True)

    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / "courbes_CNN.png", dpi=150)
    plt.show()


def tracer_confusion(labels, preds, classes, nom="CNN"):
    cm = confusion_matrix(labels, preds)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=classes, yticklabels=classes)
    plt.title(f"Matrice de confusion — {nom}")
    plt.xlabel("Prédit")
    plt.ylabel("Réel")
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / f"confusion_{nom}.png", dpi=150)
    plt.show()


def visualiser_exemples(dataset, model, device, n=8):
    """Affiche des exemples avec la prédiction du modèle."""
    model.eval()
    fig, axes = plt.subplots(2, n//2, figsize=(14, 5))
    axes = axes.flatten()

    indices = torch.randperm(len(dataset))[:n]
    for i, idx in enumerate(indices):
        img, label = dataset[idx]
        with torch.no_grad():
            pred = model(img.unsqueeze(0).to(device)).argmax(1).item()
        axes[i].imshow(img.squeeze(), cmap='gray')
        couleur = 'green' if pred == label else 'red'
        axes[i].set_title(f"Réel:{label} | Préd:{pred}", color=couleur)
        axes[i].axis('off')

    plt.suptitle("Exemples de prédictions (vert=correct, rouge=erreur)")
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / "exemples_predictions.png", dpi=150)
    plt.show()


def tracer_comparaison(resultats):
    """
    Barre de comparaison entre les modèles.
    resultats : dict {nom_modele: test_accuracy}
    """
    noms  = list(resultats.keys())
    accs  = [resultats[n] * 100 for n in noms]
    colors = ['#5DCAA5', '#7F77DD', '#D85A30']

    plt.figure(figsize=(8, 5))
    bars = plt.bar(noms, accs, color=colors[:len(noms)], width=0.5)
    for bar, acc in zip(bars, accs):
        plt.text(bar.get_x() + bar.get_width()/2,
                 bar.get_height() + 0.3,
                 f"{acc:.2f}%", ha='center', fontsize=11)
    plt.ylim(0, 105)
    plt.ylabel("Test Accuracy (%)")
    plt.title("Comparaison des modèles sur MNIST")
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / "comparaison_modeles.png", dpi=150)
    plt.show()


# ============================================================
# ÉTUDE DE L'INFLUENCE DES HYPERPARAMÈTRES
# ============================================================

def etude_hyperparametres(train_loader, val_loader, device):
    """
    Teste l'influence de : pooling, padding, stride, nb filtres.
    Compare val_accuracy après 5 époques rapides.
    """
    print("\n=== Étude des hyperparamètres (5 époques chacun) ===\n")
    resultats = {}

    configs = {
        "MaxPool + ReLU"    : LeNetAmeliore(10),
        "AvgPool + Sigmoid" : LeNet(10),
        "Plus de filtres"   : _lenet_gros_filtres(),
        "Sans padding"      : _lenet_sans_padding(),
    }

    for nom, model in configs.items():
        model = model.to(device)
        crit  = nn.CrossEntropyLoss()
        opt   = optim.Adam(model.parameters(), lr=0.001)

        print(f"--- {nom} ---")
        for _ in range(5):
            train_epoch(model, train_loader, crit, opt, device)
        _, va = evaluate(model, val_loader, crit, device)
        resultats[nom] = va
        print(f"  Val accuracy : {va:.4f}\n")

    print("=== Résumé ===")
    for nom, acc in sorted(resultats.items(), key=lambda x: -x[1]):
        print(f"  {nom:30s} : {acc:.4f}")

    return resultats


def _lenet_gros_filtres():
    """LeNet avec plus de filtres dans les couches conv."""
    return nn.Sequential(
        nn.Conv2d(1, 16, kernel_size=5, padding=2),
        nn.ReLU(),
        nn.MaxPool2d(2, 2),
        nn.Conv2d(16, 32, kernel_size=5),
        nn.ReLU(),
        nn.MaxPool2d(2, 2),
        nn.Flatten(),
        nn.Linear(32 * 5 * 5, 120),
        nn.ReLU(),
        nn.Linear(120, 10)
    )


def _lenet_sans_padding():
    """LeNet sans padding sur la première conv (réduit la taille)."""
    return nn.Sequential(
        nn.Conv2d(1, 6, kernel_size=5, padding=0),
        nn.ReLU(),
        nn.MaxPool2d(2, 2),
        nn.Conv2d(6, 16, kernel_size=5),
        nn.ReLU(),
        nn.MaxPool2d(2, 2),
        nn.Flatten(),
        nn.Linear(16 * 4 * 4, 120),
        nn.ReLU(),
        nn.Linear(120, 10)
    )


# ============================================================
# SCRIPT PRINCIPAL
# ============================================================

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device : {device}\n")

    # --- 1. Opérations manuelles ---
    print("=" * 55)
    print("PARTIE 1 — Opérations CNN manuelles")
    print("=" * 55)
    demo_detection_contours()
    print()
    apprendre_noyau()
    print()
    comparer_avec_pytorch()

    # --- 2. Données ---
    print("\n" + "=" * 55)
    print("PARTIE 2 — Chargement MNIST")
    print("=" * 55)
    train_loader, val_loader, test_loader, dataset = charger_mnist()

    classes = [str(i) for i in range(10)]

    # --- 3. LeNet classique ---
    print("\n" + "=" * 55)
    print("PARTIE 3 — Entraînement LeNet classique")
    print("=" * 55)
    lenet = LeNet(10).to(device)
    hist_lenet = entrainer(
        lenet, train_loader, val_loader, device,
        n_epochs=10, nom="lenet"
    )

    # --- 4. LeNet amélioré ---
    print("\n" + "=" * 55)
    print("PARTIE 4 — Entraînement LeNet amélioré")
    print("=" * 55)
    lenet_v2 = LeNetAmeliore(10).to(device)
    hist_lenet_v2 = entrainer(
        lenet_v2, train_loader, val_loader, device,
        n_epochs=10, nom="lenet_ameliore"
    )

    # --- 5. MLP pour comparaison ---
    print("\n" + "=" * 55)
    print("PARTIE 5 — Entraînement MLP (comparaison)")
    print("=" * 55)
    mlp_img = MLPImage(10).to(device)
    hist_mlp = entrainer(
        mlp_img, train_loader, val_loader, device,
        n_epochs=10, nom="mlp_image"
    )

    # --- 6. Évaluation finale ---
    print("\n" + "=" * 55)
    print("PARTIE 6 — Évaluation finale")
    print("=" * 55)

    resultats_test = {}
    modeles_a_evaluer = [
        ("LeNet", "lenet", lenet),
        ("LeNet amélioré", "lenet_ameliore", lenet_v2),
        ("MLP", "mlp_image", mlp_img),
    ]
    for nom, checkpoint_nom, model in modeles_a_evaluer:
        # Recharger le meilleur checkpoint
        model.load_state_dict(torch.load(
            MODELES_DIR / f"{checkpoint_nom}_meilleur.params",
            map_location=device
        ))
        labels, preds = collecter_predictions(model, test_loader, device)
        afficher_metriques(labels, preds, classes)
        tracer_confusion(labels, preds, classes, nom=nom)
        resultats_test[nom] = accuracy_score(labels, preds)

    # --- 7. Courbes comparatives ---
    tracer_courbes(
        [hist_lenet, hist_lenet_v2, hist_mlp],
        ["LeNet", "LeNet amélioré", "MLP"]
    )

    # --- 8. Barre de comparaison ---
    tracer_comparaison(resultats_test)

    # --- 9. Visualisation noyaux + feature maps ---
    X_sample = next(iter(test_loader))[0][:1].to(device)
    lenet_v2.eval()
    visualiser_noyaux_et_featuremaps(lenet_v2, X_sample)

    # --- 10. Exemples de prédictions ---
    visualiser_exemples(dataset, lenet_v2, device, n=8)

    # --- 11. Étude hyperparamètres ---
    etude_hyperparametres(train_loader, val_loader, device)