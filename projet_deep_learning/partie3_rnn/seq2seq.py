# ============================================================
# PARTIE III — FICHIER 2 : Architecture Seq2Seq
# Encodeur GRU + Décodeur conditionnel + Teacher forcing
# ============================================================

import torch
from torch import nn
import random


# ============================================================
# ENCODEUR
# ============================================================

class Encodeur(nn.Module):
    """
    Encodeur GRU : lit la séquence source et produit
    un état caché résumant toute la phrase.

    Paramètres :
        vocab_src   : taille du vocabulaire source
        embed_dim   : dimension des embeddings
        hidden_size : taille de l'état caché
        n_layers    : nombre de couches GRU
        dropout     : taux de dropout
    """

    def __init__(self, vocab_src, embed_dim=128,
                 hidden_size=256, n_layers=2, dropout=0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_src, embed_dim, padding_idx=0)
        self.gru       = nn.GRU(
            embed_dim, hidden_size,
            num_layers=n_layers,
            batch_first=True,
            dropout=dropout if n_layers > 1 else 0
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, src):
        # src : (batch, src_len)
        emb = self.dropout(self.embedding(src))    # (batch, src_len, embed_dim)
        outputs, hidden = self.gru(emb)
        # outputs : (batch, src_len, hidden_size)
        # hidden  : (n_layers, batch, hidden_size)
        return outputs, hidden


# ============================================================
# DÉCODEUR
# ============================================================

class Decodeur(nn.Module):
    """
    Décodeur GRU conditionnel : génère la séquence cible
    token par token, conditionné sur l'état de l'encodeur.

    Paramètres :
        vocab_tgt   : taille du vocabulaire cible
        embed_dim   : dimension des embeddings
        hidden_size : taille de l'état caché
        n_layers    : nombre de couches GRU
        dropout     : taux de dropout
    """

    def __init__(self, vocab_tgt, embed_dim=128,
                 hidden_size=256, n_layers=2, dropout=0.3):
        super().__init__()
        self.vocab_tgt = vocab_tgt

        self.embedding = nn.Embedding(vocab_tgt, embed_dim, padding_idx=0)
        self.gru       = nn.GRU(
            embed_dim, hidden_size,
            num_layers=n_layers,
            batch_first=True,
            dropout=dropout if n_layers > 1 else 0
        )
        self.dropout = nn.Dropout(dropout)
        self.fc      = nn.Linear(hidden_size, vocab_tgt)

    def forward(self, tgt_token, hidden):
        # tgt_token : (batch,) — un seul token à la fois
        # hidden    : (n_layers, batch, hidden_size)
        tgt_token = tgt_token.unsqueeze(1)                     # (batch, 1)
        emb       = self.dropout(self.embedding(tgt_token))    # (batch, 1, embed_dim)
        output, hidden = self.gru(emb, hidden)                 # (batch, 1, hidden_size)
        pred = self.fc(output.squeeze(1))                      # (batch, vocab_tgt)
        return pred, hidden


# ============================================================
# MODÈLE SEQ2SEQ COMPLET
# ============================================================

class Seq2Seq(nn.Module):
    """
    Modèle Seq2Seq complet = Encodeur + Décodeur.

    Pendant l'entraînement : teacher forcing (on donne
    le vrai token précédent au décodeur).
    Pendant l'inférence : le décodeur réutilise sa propre
    prédiction (auto-régressif).
    """

    def __init__(self, encodeur, decodeur,
                 token_bos, token_eos, device):
        super().__init__()
        self.encodeur  = encodeur
        self.decodeur  = decodeur
        self.token_bos = token_bos
        self.token_eos = token_eos
        self.device    = device

    def forward(self, src, tgt, teacher_forcing_ratio=0.5):
        """
        src : (batch, src_len)
        tgt : (batch, tgt_len)
        Retourne les logits : (batch, tgt_len, vocab_tgt)
        """
        batch_size = src.shape[0]
        tgt_len    = tgt.shape[1]
        vocab_tgt  = self.decodeur.vocab_tgt

        # Stocker toutes les sorties du décodeur
        sorties = torch.zeros(batch_size, tgt_len, vocab_tgt).to(self.device)

        # 1. Encoder la source
        _, hidden = self.encodeur(src)

        # 2. Premier token : <bos>
        input_token = tgt[:, 0]

        # 3. Décoder token par token
        for t in range(1, tgt_len):
            pred, hidden = self.decodeur(input_token, hidden)
            sorties[:, t, :] = pred

            # Teacher forcing : vrai token ou prédiction ?
            utiliser_vrai = random.random() < teacher_forcing_ratio
            input_token = tgt[:, t] if utiliser_vrai else pred.argmax(1)

        return sorties

    def traduire(self, src, max_len=50):
        """
        Inférence auto-régressive (sans teacher forcing).
        Retourne la séquence de tokens prédits.
        """
        self.eval()
        with torch.no_grad():
            _, hidden   = self.encodeur(src)
            input_token = torch.tensor([self.token_bos] * src.shape[0]).to(self.device)
            tokens      = []

            for _ in range(max_len):
                pred, hidden = self.decodeur(input_token, hidden)
                next_token   = pred.argmax(1)
                tokens.append(next_token.cpu())

                # Arrêter si tous les exemples ont produit <eos>
                if (next_token == self.token_eos).all():
                    break
                input_token = next_token

        return torch.stack(tokens, dim=1)   # (batch, longueur_generee)


# ============================================================
# FONCTION DE PERTE MASQUÉE
# ============================================================

def perte_masquee(logits, cibles, padding_idx=0):
    """
    Cross-entropy en ignorant les positions de padding.
    logits  : (batch, seq_len, vocab)
    cibles  : (batch, seq_len)
    """
    batch_size, seq_len, vocab = logits.shape
    logits_flat  = logits.reshape(-1, vocab)
    cibles_flat  = cibles.reshape(-1)

    criterion = nn.CrossEntropyLoss(ignore_index=padding_idx)
    return criterion(logits_flat, cibles_flat)