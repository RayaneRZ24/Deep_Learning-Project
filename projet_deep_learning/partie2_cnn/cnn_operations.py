# ============================================================
# PARTIE II — FICHIER 1 : Opérations CNN manuelles
# Corrélation croisée 2D, max-pooling, average-pooling
# ============================================================

from pathlib import Path
import torch
from torch import nn
import matplotlib.pyplot as plt


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
OUTPUTS_DIR = PROJECT_DIR / "outputs_p2"

OUTPUTS_DIR.mkdir(exist_ok=True)


# ============================================================
# CORRÉLATION CROISÉE 2D MANUELLE
# ============================================================

def corr2d(X, K):
    """
    Calcule la corrélation croisée 2D entre X et K.
    X : matrice 2D d'entrée (H x W)
    K : noyau 2D (h x w)
    Retourne Y de taille (H-h+1) x (W-w+1)
    """
    h, w = K.shape
    H, W = X.shape
    Y = torch.zeros((H - h + 1, W - w + 1))
    for i in range(Y.shape[0]):
        for j in range(Y.shape[1]):
            Y[i, j] = (X[i:i+h, j:j+w] * K).sum()
    return Y


def corr2d_multi_in(X, K):
    """
    Corrélation croisée avec plusieurs canaux d'entrée.
    X : (c_in, H, W)
    K : (c_in, h, w)
    Retourne Y de taille (H-h+1) x (W-w+1)
    """
    return sum(corr2d(x, k) for x, k in zip(X, K))


def corr2d_multi_in_out(X, K):
    """
    Corrélation croisée avec plusieurs canaux d'entrée ET de sortie.
    X : (c_in, H, W)
    K : (c_out, c_in, h, w)
    Retourne Y de taille (c_out, H-h+1, W-w+1)
    """
    return torch.stack([corr2d_multi_in(X, k) for k in K], dim=0)


def corr2d_1x1(X, K):
    """
    Convolution 1x1 : mélange les canaux sans regarder les voisins.
    X : (c_in, H, W)
    K : (c_out, c_in, 1, 1)
    """
    c_in, H, W = X.shape
    c_out = K.shape[0]
    X_flat = X.reshape((c_in, H * W))
    K_flat = K.reshape((c_out, c_in))
    Y = torch.matmul(K_flat, X_flat)
    return Y.reshape((c_out, H, W))


# ============================================================
# POOLING MANUEL
# ============================================================

def pool2d(X, pool_size, mode='max'):
    """
    Pooling 2D manuel.
    X         : matrice 2D
    pool_size : tuple (ph, pw)
    mode      : 'max' ou 'avg'
    """
    p_h, p_w = pool_size
    Y = torch.zeros((X.shape[0] - p_h + 1, X.shape[1] - p_w + 1))
    for i in range(Y.shape[0]):
        for j in range(Y.shape[1]):
            region = X[i:i+p_h, j:j+p_w]
            if mode == 'max':
                Y[i, j] = region.max()
            elif mode == 'avg':
                Y[i, j] = region.mean()
            else:
                raise ValueError("mode doit être 'max' ou 'avg'")
    return Y


# ============================================================
# CALCULS MANUELS DE TAILLE DE SORTIE
# ============================================================

def taille_sortie_conv(H, W, kh, kw, ph=0, pw=0, sh=1, sw=1):
    """
    Calcule la taille de sortie d'une convolution.
    H, W  : taille de l'entrée
    kh,kw : taille du noyau
    ph,pw : padding
    sh,sw : stride
    """
    H_out = (H - kh + 2 * ph) // sh + 1
    W_out = (W - kw + 2 * pw) // sw + 1
    print(f"Entrée : {H}x{W} | Noyau : {kh}x{kw} | "
          f"Padding : {ph},{pw} | Stride : {sh},{sw}")
    print(f"Sortie : {H_out}x{W_out}")
    return H_out, W_out


# ============================================================
# DÉTECTION DE CONTOURS
# ============================================================

def demo_detection_contours():
    """Démontre la détection de contours avec un filtre simple."""
    X = torch.ones((6, 8))
    X[:, 2:6] = 0
    print("Image d'entrée :")
    print(X)

    K = torch.tensor([[1.0, -1.0]])
    Y = corr2d(X, K)
    print("\nRésultat après filtre [1, -1] :")
    print(Y)
    print("Les valeurs non nulles indiquent les contours verticaux.")


# ============================================================
# APPRENTISSAGE AUTOMATIQUE D'UN NOYAU
# ============================================================

def apprendre_noyau():
    """
    Montre qu'une conv peut apprendre un filtre automatiquement
    à partir de paires (entrée, sortie cible).
    """
    X = torch.ones((6, 8))
    X[:, 2:6] = 0
    K_vrai = torch.tensor([[1.0, -1.0]])
    Y_cible = corr2d(X, K_vrai)

    # Couche convolutionnelle à apprendre
    conv = nn.Conv2d(1, 1, kernel_size=(1, 2), bias=False)
    X_4d = X.reshape(1, 1, 6, 8)
    Y_4d = Y_cible.reshape(1, 1, 6, 7)

    lr = 3e-2
    print("=== Apprentissage du noyau ===")
    for epoch in range(20):
        Y_hat = conv(X_4d)
        loss = ((Y_hat - Y_4d) ** 2).sum()
        conv.zero_grad()
        loss.backward()
        with torch.no_grad():
            conv.weight -= lr * conv.weight.grad
        if (epoch + 1) % 5 == 0:
            print(f"  Époque {epoch+1:2d} | Loss : {loss.item():.4f}")

    print(f"\nNoyau appris  : {conv.weight.data.squeeze()}")
    print(f"Noyau attendu : {K_vrai.squeeze()}")


# ============================================================
# COMPARAISON MANUELLE vs PYTORCH
# ============================================================

def comparer_avec_pytorch():
    """Compare nos implémentations manuelles avec PyTorch."""
    print("=== Corrélation croisée : manuelle vs PyTorch ===")
    X = torch.randn(1, 3, 8, 8)   # batch=1, canaux=3, 8x8
    K = torch.randn(6, 3, 3, 3)   # 6 filtres, 3 canaux, noyau 3x3

    conv_pytorch = nn.Conv2d(3, 6, kernel_size=3, bias=False)
    with torch.no_grad():
        conv_pytorch.weight.copy_(K)

    sortie_pytorch = conv_pytorch(X)
    print(f"  Sortie PyTorch : {sortie_pytorch.shape}")

    print("\n=== Pooling : manuel vs PyTorch ===")
    X2 = torch.arange(16, dtype=torch.float32).reshape(4, 4)
    Y_max_manuel = pool2d(X2, (2, 2), mode='max')
    Y_avg_manuel = pool2d(X2, (2, 2), mode='avg')

    pool_max = nn.MaxPool2d(kernel_size=2, stride=1)
    pool_avg = nn.AvgPool2d(kernel_size=2, stride=1)
    Y_max_torch = pool_max(X2.reshape(1, 1, 4, 4)).squeeze()
    Y_avg_torch = pool_avg(X2.reshape(1, 1, 4, 4)).squeeze()

    print(f"  Max-pool manuel :\n{Y_max_manuel}")
    print(f"  Max-pool PyTorch:\n{Y_max_torch}")
    print(f"  Identiques : {torch.allclose(Y_max_manuel, Y_max_torch)}")
    print(f"\n  Avg-pool manuel :\n{Y_avg_manuel}")
    print(f"  Avg-pool PyTorch:\n{Y_avg_torch}")
    print(f"  Identiques : {torch.allclose(Y_avg_manuel, Y_avg_torch)}")

    print("\n=== Tailles de sortie ===")
    print("Exemple 1 — conserver la taille :")
    taille_sortie_conv(8, 8, 3, 3, ph=1, pw=1, sh=1, sw=1)
    print("\nExemple 2 — réduire avec stride=2 :")
    taille_sortie_conv(8, 8, 3, 3, ph=1, pw=1, sh=2, sw=2)
    print("\nExemple 3 — LeNet Conv1 :")
    taille_sortie_conv(28, 28, 5, 5, ph=2, pw=2, sh=1, sw=1)


# ============================================================
# VISUALISATION DES NOYAUX ET FEATURE MAPS
# ============================================================

def visualiser_noyaux_et_featuremaps(model, X_sample):
    """
    Visualise les noyaux de la première couche conv
    et les feature maps produites.
    X_sample : tenseur (1, 1, 28, 28)
    """
    if hasattr(model, 'net'):
        conv1 = model.net[0]
    elif hasattr(model, 'features'):
        conv1 = model.features[0]
    else:
        raise AttributeError("Impossible de localiser la première couche convolutionnelle du modèle.")

    poids = conv1.weight.data

    nb_filtres = min(6, poids.shape[0])
    fig, axes = plt.subplots(2, nb_filtres, figsize=(15, 5))
    fig.suptitle("Noyaux et feature maps — Conv1", fontsize=13)

    activations = {}
    def hook_fn(module, input, output):
        activations['conv1'] = output.detach()

    handle = conv1.register_forward_hook(hook_fn)
    with torch.no_grad():
        model(X_sample)
    handle.remove()

    feat = activations['conv1'].squeeze(0)

    for i in range(nb_filtres):
        axes[0, i].imshow(poids[i, 0].numpy(), cmap='gray')
        axes[0, i].set_title(f"Filtre {i+1}")
        axes[0, i].axis('off')

        axes[1, i].imshow(feat[i].numpy(), cmap='gray')
        axes[1, i].set_title(f"Feature map {i+1}")
        axes[1, i].axis('off')

    axes[0, 0].set_ylabel("Noyaux", fontsize=11)
    axes[1, 0].set_ylabel("Feature maps", fontsize=11)
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / "noyaux_featuremaps.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    print("=" * 50)
    print("DÉMO — Opérations CNN manuelles")
    print("=" * 50)

    demo_detection_contours()
    print()
    apprendre_noyau()
    print()
    comparer_avec_pytorch()