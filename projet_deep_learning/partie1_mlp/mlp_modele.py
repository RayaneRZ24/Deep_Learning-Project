# ============================================================
# PARTIE I — ÉTAPE 2 : Construction des modèles MLP
# Version Sequential + Version classe personnalisée
# ============================================================

import torch
from torch import nn
from torch.nn import functional as F


# ============================================================
# VERSION 1 : nn.Sequential
# ============================================================

def construire_mlp_sequential(n_entree=11, n_sortie=2):
    """
    MLP simple construit avec nn.Sequential.
    Avantage  : rapide à écrire
    Limite    : pas de branchements, logique linéaire uniquement
    """
    model = nn.Sequential(
        nn.Linear(n_entree, 128),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(128, 64),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(64, n_sortie)
    )
    return model


# ============================================================
# VERSION 2 : Classe personnalisée (nn.Module)
# ============================================================

class MonMLP(nn.Module):
    """
    MLP pour classifier la qualité du vin.

    Architecture :
        Entrée (11) -> Cachée1 (128) -> ReLU -> Dropout
                    -> Cachée2 (64)  -> ReLU -> Dropout
                    -> Sortie (2)

    Paramètres :
        n_entree  : nombre de features en entrée (11 pour Wine Quality)
        n_cachee1 : taille de la première couche cachée
        n_cachee2 : taille de la deuxième couche cachée
        n_sortie  : nombre de classes (2 : bon / mauvais vin)
        dropout   : taux de dropout pour la régularisation
    """

    def __init__(self, n_entree=11, n_cachee1=128, n_cachee2=64,
                 n_sortie=2, dropout=0.3):
        super().__init__()  # Obligatoire pour hériter de nn.Module

        self.couche1 = nn.Linear(n_entree,  n_cachee1)
        self.couche2 = nn.Linear(n_cachee1, n_cachee2)
        self.sortie  = nn.Linear(n_cachee2, n_sortie)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        """
        Définit le chemin des données à travers le réseau.
        Appelé automatiquement par model(x).
        """
        x = F.relu(self.couche1(x))
        x = self.dropout(x)
        x = F.relu(self.couche2(x))
        x = self.dropout(x)
        x = self.sortie(x)
        return x


# ============================================================
# INSPECTION DES PARAMÈTRES
# ============================================================

def inspecter_modele(model):
    """Affiche les paramètres du modèle : nom, forme, nb de valeurs."""
    print("=" * 60)
    print("INSPECTION DES PARAMÈTRES")
    print("=" * 60)
    total = 0
    for nom, param in model.named_parameters():
        nb = param.numel()
        total += nb
        print(f"  {nom:25s} | {str(param.shape):25s} | {nb:6d} params")
    print(f"\n  Total entraînable : {total:,} paramètres")
    print("=" * 60)

    print("\nClés du state_dict :")
    for cle in model.state_dict():
        print(f"  {cle}")


if __name__ == "__main__":
    print("=== Version Sequential ===")
    net_seq = construire_mlp_sequential()
    print(net_seq)

    print("\n=== Version Classe ===")
    net_cls = MonMLP()
    print(net_cls)

    print()
    inspecter_modele(net_cls)

    # Test rapide avec un faux batch
    x = torch.randn(4, 11)
    out_seq = net_seq(x)
    out_cls = net_cls(x)
    print(f"\nSortie Sequential : {out_seq.shape}")
    print(f"Sortie Classe     : {out_cls.shape}")