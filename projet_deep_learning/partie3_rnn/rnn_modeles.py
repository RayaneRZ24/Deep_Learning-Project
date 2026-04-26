# ============================================================
# PARTIE III — FICHIER 1 : Modèles RNN, LSTM, GRU
# ============================================================

import torch
from torch import nn
from torch.nn import functional as F


# ============================================================
# RNN SIMPLE
# ============================================================

class MonRNN(nn.Module):
    """
    RNN simple pour modélisation de séquences.

    Architecture :
        Entrée (vocab_size) -> Embedding -> RNN -> FC -> Sortie

    Paramètres :
        vocab_size  : taille du vocabulaire
        embed_dim   : dimension des embeddings
        hidden_size : taille de l'état caché
        n_layers    : nombre de couches RNN empilées
        n_classes   : nombre de classes en sortie
        dropout     : taux de dropout entre les couches
    """

    def __init__(self, vocab_size, embed_dim=64, hidden_size=128,
                 n_layers=1, n_classes=2, dropout=0.3):
        super().__init__()
        self.hidden_size = hidden_size
        self.n_layers    = n_layers

        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.rnn       = nn.RNN(
            input_size=embed_dim,
            hidden_size=hidden_size,
            num_layers=n_layers,
            batch_first=True,
            dropout=dropout if n_layers > 1 else 0
        )
        self.dropout = nn.Dropout(dropout)
        self.fc      = nn.Linear(hidden_size, n_classes)

    def forward(self, x):
        # x : (batch, seq_len)
        emb = self.dropout(self.embedding(x))       # (batch, seq_len, embed_dim)
        out, hn = self.rnn(emb)                      # out: (batch, seq_len, hidden)
        last = out[:, -1, :]                         # Dernier pas de temps
        return self.fc(self.dropout(last))


# ============================================================
# LSTM
# ============================================================

class MonLSTM(nn.Module):
    """
    LSTM pour modélisation de séquences.
    Avantage sur RNN : gère mieux les longues dépendances
    grâce aux portes d'oubli, d'entrée et de sortie.
    """

    def __init__(self, vocab_size, embed_dim=64, hidden_size=128,
                 n_layers=1, n_classes=2, dropout=0.3):
        super().__init__()
        self.hidden_size = hidden_size
        self.n_layers    = n_layers

        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm      = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_size,
            num_layers=n_layers,
            batch_first=True,
            dropout=dropout if n_layers > 1 else 0
        )
        self.dropout = nn.Dropout(dropout)
        self.fc      = nn.Linear(hidden_size, n_classes)

    def forward(self, x):
        emb = self.dropout(self.embedding(x))
        out, (hn, cn) = self.lstm(emb)    # hn: état caché, cn: état cellule
        last = out[:, -1, :]
        return self.fc(self.dropout(last))


# ============================================================
# GRU
# ============================================================

class MonGRU(nn.Module):
    """
    GRU pour modélisation de séquences.
    Plus simple que LSTM (2 portes au lieu de 3),
    souvent aussi performant avec moins de paramètres.
    """

    def __init__(self, vocab_size, embed_dim=64, hidden_size=128,
                 n_layers=1, n_classes=2, dropout=0.3):
        super().__init__()
        self.hidden_size = hidden_size
        self.n_layers    = n_layers

        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.gru       = nn.GRU(
            input_size=embed_dim,
            hidden_size=hidden_size,
            num_layers=n_layers,
            batch_first=True,
            dropout=dropout if n_layers > 1 else 0
        )
        self.dropout = nn.Dropout(dropout)
        self.fc      = nn.Linear(hidden_size, n_classes)

    def forward(self, x):
        emb = self.dropout(self.embedding(x))
        out, hn = self.gru(emb)
        last = out[:, -1, :]
        return self.fc(self.dropout(last))


# ============================================================
# INSPECTION
# ============================================================

def inspecter_modele(model, nom=""):
    print(f"\n=== {nom} ===")
    total = 0
    for n, p in model.named_parameters():
        total += p.numel()
        print(f"  {n:30s} | {str(p.shape):25s} | {p.numel():,}")
    print(f"  Total : {total:,} paramètres")


if __name__ == "__main__":
    VOCAB = 5000
    rnn  = MonRNN(VOCAB)
    lstm = MonLSTM(VOCAB)
    gru  = MonGRU(VOCAB)

    inspecter_modele(rnn,  "RNN simple")
    inspecter_modele(lstm, "LSTM")
    inspecter_modele(gru,  "GRU")

    # Test rapide
    x = torch.randint(0, VOCAB, (8, 50))   # batch=8, seq_len=50
    print(f"\nSortie RNN  : {rnn(x).shape}")
    print(f"Sortie LSTM : {lstm(x).shape}")
    print(f"Sortie GRU  : {gru(x).shape}")