# ============================================================
# PARTIE II — FICHIER 2 : Architecture LeNet + variantes
# ============================================================

import torch
from torch import nn


# ============================================================
# LENET CLASSIQUE
# ============================================================

class LeNet(nn.Module):
    """
    LeNet-5 adapté pour MNIST (28x28, niveaux de gris).

    Architecture :
        (1,28,28) -> Conv1(6,5x5,p=2) -> Sigmoid -> AvgPool(2x2)
               -> (6,14,14)
               -> Conv2(16,5x5)      -> Sigmoid -> AvgPool(2x2)
               -> (16,5,5) -> Flatten -> 400
               -> FC1(120) -> Sigmoid
               -> FC2(84)  -> Sigmoid
               -> Sortie(10)
    """

    def __init__(self, num_classes=10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 6, kernel_size=5, padding=2),
            nn.Sigmoid(),
            nn.AvgPool2d(kernel_size=2, stride=2),

            nn.Conv2d(6, 16, kernel_size=5),
            nn.Sigmoid(),
            nn.AvgPool2d(kernel_size=2, stride=2),

            nn.Flatten(),
            nn.Linear(16 * 5 * 5, 120),
            nn.Sigmoid(),
            nn.Linear(120, 84),
            nn.Sigmoid(),
            nn.Linear(84, num_classes)
        )

    def forward(self, x):
        return self.net(x)


# ============================================================
# LENET AMÉLIORÉ (avec ReLU + MaxPool + BatchNorm)
# ============================================================

class LeNetAmeliore(nn.Module):
    """
    Version améliorée de LeNet :
    - ReLU à la place de Sigmoid (meilleur gradient)
    - MaxPool à la place de AvgPool (garde les features fortes)
    - BatchNorm pour stabiliser l'entraînement
    - Dropout pour réduire le surapprentissage
    """

    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 6, kernel_size=5, padding=2),
            nn.BatchNorm2d(6),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),

            nn.Conv2d(6, 16, kernel_size=5),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(16 * 5 * 5, 120),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(120, 84),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(84, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


# ============================================================
# MLP SIMPLE (pour comparaison avec CNN)
# ============================================================

class MLPImage(nn.Module):
    """
    MLP simple qui aplatit l'image avant de la traiter.
    Utilisé pour comparer avec LeNet sur le même dataset.
    Entrée : image 28x28 = 784 pixels aplatis
    """

    def __init__(self, num_classes=10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        return self.net(x)


# ============================================================
# INSPECTION DES DIMENSIONS
# ============================================================

def inspecter_dimensions(model, input_shape=(1, 1, 28, 28)):
    """
    Passe un faux batch à travers le modèle et affiche
    la forme du tenseur après chaque couche.
    """
    print(f"=== Dimensions — {model.__class__.__name__} ===")
    print(f"Entrée : {input_shape}")

    X = torch.randn(*input_shape)

    if hasattr(model, 'net'):
        couches = model.net
    elif hasattr(model, 'features'):
        couches = list(model.features) + list(model.classifier)
    else:
        couches = list(model.children())

    for couche in couches:
        X = couche(X)
        print(f"  {couche.__class__.__name__:20s} -> {tuple(X.shape)}")

    total = sum(p.numel() for p in model.parameters())
    print(f"\nTotal paramètres : {total:,}")
    return X


if __name__ == "__main__":
    print("LeNet classique :")
    lenet = LeNet()
    inspecter_dimensions(lenet)

    print("\nLeNet amélioré :")
    lenet_v2 = LeNetAmeliore()
    inspecter_dimensions(lenet_v2)

    print("\nMLP image :")
    mlp_img = MLPImage()
    inspecter_dimensions(mlp_img)