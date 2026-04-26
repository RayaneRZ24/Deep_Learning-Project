# ============================================================
# PARTIE III — FICHIER 4 : Entraînement et évaluation complète
# RNN / LSTM / GRU + Seq2Seq + BPTT + Gradient clipping
# ============================================================

from pathlib import Path
import math
from collections import Counter

import matplotlib.pyplot as plt
import torch
import torch.optim as optim
from torch import nn
from torch.utils.data import DataLoader, Dataset

from decoding import comparer_decodages, evaluer_bleu
from rnn_modeles import MonGRU, MonLSTM, MonRNN, inspecter_modele
from seq2seq import Decodeur, Encodeur, Seq2Seq, perte_masquee


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
MODELES_DIR = SCRIPT_DIR / "modeles_sauvegardes"
OUTPUTS_DIR = PROJECT_DIR / "outputs_p3"

MODELES_DIR.mkdir(exist_ok=True)
OUTPUTS_DIR.mkdir(exist_ok=True)


PHRASES_POS = [
    "this film is great and very enjoyable",
    "i loved this movie it was fantastic",
    "excellent film with great performances",
    "wonderful story beautifully told",
    "amazing movie i really enjoyed it",
    "brilliant acting and great direction",
    "one of the best films i have seen",
    "a masterpiece of modern cinema",
    "highly recommended fantastic story",
    "superb film with outstanding performances",
] * 50

PHRASES_NEG = [
    "this film is terrible and very boring",
    "i hated this movie it was awful",
    "bad film with poor performances",
    "dull story poorly executed",
    "horrible movie i did not enjoy it",
    "terrible acting and bad direction",
    "one of the worst films i have seen",
    "a complete waste of time",
    "not recommended boring story",
    "awful film with weak performances",
] * 50


class VocabulaireTexte:
    PAD = 0
    BOS = 1
    EOS = 2
    UNK = 3

    def __init__(self, phrases, min_freq=1):
        compteur = Counter()
        for phrase in phrases:
            compteur.update(phrase.lower().split())

        self.token_to_idx = {
            '<pad>': self.PAD,
            '<bos>': self.BOS,
            '<eos>': self.EOS,
            '<unk>': self.UNK,
        }
        for token, freq in compteur.items():
            if freq >= min_freq:
                self.token_to_idx[token] = len(self.token_to_idx)

        self.idx_to_token = {idx: token for token, idx in self.token_to_idx.items()}

    def encoder(self, phrase, max_len=30):
        tokens = phrase.lower().split()[:max_len]
        ids = [self.token_to_idx.get(token, self.UNK) for token in tokens]
        ids = ids + [self.PAD] * (max_len - len(ids))
        return ids

    def __len__(self):
        return len(self.token_to_idx)


class DatasetSentiment(Dataset):
    def __init__(self, phrases_pos, phrases_neg, vocab, max_len=30):
        self.data = []
        for phrase in phrases_pos:
            self.data.append((vocab.encoder(phrase, max_len), 1))
        for phrase in phrases_neg:
            self.data.append((vocab.encoder(phrase, max_len), 0))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        tokens, label = self.data[idx]
        return torch.tensor(tokens, dtype=torch.long), torch.tensor(label)


class DatasetSeq2Seq(Dataset):
    def __init__(self, phrases, vocab, max_len=20):
        self.data = []

        for phrase in phrases:
            mots = phrase.lower().split()[:max_len - 2]
            mots_inv = mots[::-1]

            src = ([vocab.BOS] +
                   [vocab.token_to_idx.get(mot, vocab.UNK) for mot in mots] +
                   [vocab.EOS])
            src = src + [vocab.PAD] * (max_len - len(src))

            tgt = ([vocab.BOS] +
                   [vocab.token_to_idx.get(mot, vocab.UNK) for mot in mots_inv] +
                   [vocab.EOS])
            tgt = tgt + [vocab.PAD] * (max_len - len(tgt))

            self.data.append((
                torch.tensor(src[:max_len], dtype=torch.long),
                torch.tensor(tgt[:max_len], dtype=torch.long),
            ))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]


def train_epoch_cls(model, loader, criterion, optimizer, device, clip=1.0):
    model.train()
    total_loss, correct, total = 0, 0, 0

    for inputs, labels in loader:
        inputs, labels = inputs.to(device), labels.to(device)
        predictions = model(inputs)
        loss = criterion(predictions, labels)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        optimizer.step()

        total_loss += loss.item()
        correct += (predictions.argmax(1) == labels).sum().item()
        total += labels.size(0)

    return total_loss / len(loader), correct / total


def evaluate_cls(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0, 0, 0

    with torch.no_grad():
        for inputs, labels in loader:
            inputs, labels = inputs.to(device), labels.to(device)
            predictions = model(inputs)
            loss = criterion(predictions, labels)
            total_loss += loss.item()
            correct += (predictions.argmax(1) == labels).sum().item()
            total += labels.size(0)

    return total_loss / len(loader), correct / total


def calculer_perplexite(loss):
    return math.exp(min(loss, 100))


def entrainer_modele_cls(model, train_loader, val_loader,
                         device, n_epochs=20, lr=0.001,
                         nom="modele", clip=1.0):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    historique = {
        "train_loss": [], "val_loss": [],
        "train_acc": [], "val_acc": [],
        "train_ppl": [], "val_ppl": [],
    }
    meilleur = float('inf')

    for epoch in range(n_epochs):
        train_loss, train_acc = train_epoch_cls(
            model, train_loader, criterion, optimizer, device, clip
        )
        val_loss, val_acc = evaluate_cls(model, val_loader, criterion, device)

        historique["train_loss"].append(train_loss)
        historique["val_loss"].append(val_loss)
        historique["train_acc"].append(train_acc)
        historique["val_acc"].append(val_acc)
        historique["train_ppl"].append(calculer_perplexite(train_loss))
        historique["val_ppl"].append(calculer_perplexite(val_loss))

        if val_loss < meilleur:
            meilleur = val_loss
            torch.save(model.state_dict(), MODELES_DIR / f"{nom}_meilleur.params")

        if (epoch + 1) % 5 == 0:
            print(
                f"  Époque {epoch + 1:3d}/{n_epochs} | "
                f"Train loss: {train_loss:.4f} | Acc: {train_acc:.3f} | "
                f"PPL: {calculer_perplexite(train_loss):.2f} | "
                f"Val loss: {val_loss:.4f} | Val acc: {val_acc:.3f} | "
                f"Val PPL: {calculer_perplexite(val_loss):.2f}"
            )

    return historique


def train_epoch_seq2seq(model, loader, optimizer, device, clip=1.0):
    model.train()
    total_loss = 0

    for src, tgt in loader:
        src, tgt = src.to(device), tgt.to(device)
        logits = model(src, tgt, teacher_forcing_ratio=0.5)
        loss = perte_masquee(logits[:, 1:, :], tgt[:, 1:])

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(loader)


def evaluate_seq2seq(model, loader, device):
    model.eval()
    total_loss = 0

    with torch.no_grad():
        for src, tgt in loader:
            src, tgt = src.to(device), tgt.to(device)
            logits = model(src, tgt, teacher_forcing_ratio=0.0)
            loss = perte_masquee(logits[:, 1:, :], tgt[:, 1:])
            total_loss += loss.item()

    return total_loss / len(loader)


def entrainer_seq2seq(model, train_loader, val_loader, device, n_epochs=20, lr=0.001):
    optimizer = optim.Adam(model.parameters(), lr=lr)
    historique = {"train_loss": [], "val_loss": [], "train_ppl": [], "val_ppl": []}
    meilleur = float('inf')

    for epoch in range(n_epochs):
        train_loss = train_epoch_seq2seq(model, train_loader, optimizer, device)
        val_loss = evaluate_seq2seq(model, val_loader, device)

        historique["train_loss"].append(train_loss)
        historique["val_loss"].append(val_loss)
        historique["train_ppl"].append(calculer_perplexite(train_loss))
        historique["val_ppl"].append(calculer_perplexite(val_loss))

        if val_loss < meilleur:
            meilleur = val_loss
            torch.save(model.state_dict(), MODELES_DIR / "seq2seq_meilleur.params")

        if (epoch + 1) % 5 == 0:
            print(
                f"  Époque {epoch + 1:3d}/{n_epochs} | "
                f"Train loss: {train_loss:.4f} | PPL: {calculer_perplexite(train_loss):.2f} | "
                f"Val loss: {val_loss:.4f} | Val PPL: {calculer_perplexite(val_loss):.2f}"
            )

    return historique


def tracer_courbes(historiques, noms, cle_y="val_acc", titre="Comparaison", fichier="courbes_rnn"):
    plt.figure(figsize=(10, 5))
    for hist, nom in zip(historiques, noms):
        if cle_y in hist:
            plt.plot(hist[cle_y], label=nom)
    plt.title(titre)
    plt.xlabel("Époque")
    plt.ylabel(cle_y)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / f"{fichier}.png", dpi=150)
    plt.show()


def tracer_effet_clipping(train_loader, vocab_size, device):
    print("\n=== Effet du gradient clipping ===")
    resultats = {}

    for clip in [None, 0.1, 1.0, 5.0]:
        nom = f"clip={clip}"
        model = MonLSTM(vocab_size).to(device)
        optimizer = optim.Adam(model.parameters(), lr=0.001)
        criterion = nn.CrossEntropyLoss()
        losses = []

        for _ in range(15):
            model.train()
            loss_epoque = 0
            for inputs, labels in train_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                predictions = model(inputs)
                loss = criterion(predictions, labels)
                optimizer.zero_grad()
                loss.backward()
                if clip is not None:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
                optimizer.step()
                loss_epoque += loss.item()
            losses.append(loss_epoque / len(train_loader))

        resultats[nom] = losses
        print(f"  {nom:12s} : loss finale = {losses[-1]:.4f}")

    plt.figure(figsize=(9, 5))
    for nom, losses in resultats.items():
        plt.plot(losses, label=nom)
    plt.title("Effet du gradient clipping sur la loss")
    plt.xlabel("Époque")
    plt.ylabel("Train Loss")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / "effet_clipping.png", dpi=150)
    plt.show()


def tracer_comparaison_modeles(resultats):
    noms = list(resultats.keys())
    valeurs = [resultats[nom] for nom in noms]
    colors = ['#5DCAA5', '#7F77DD', '#D85A30']

    plt.figure(figsize=(8, 5))
    bars = plt.bar(noms, valeurs, color=colors[:len(noms)], width=0.4)
    for bar, valeur in zip(bars, valeurs):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.005,
            f"{valeur:.3f}",
            ha='center',
            fontsize=11,
        )
    plt.ylim(0, 1.05)
    plt.ylabel("Val Accuracy")
    plt.title("Comparaison RNN / LSTM / GRU")
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / "comparaison_rnn.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device : {device}\n")

    toutes_phrases = PHRASES_POS + PHRASES_NEG
    vocab = VocabulaireTexte(toutes_phrases)
    print(f"Taille du vocabulaire : {len(vocab)}")

    dataset_cls = DatasetSentiment(PHRASES_POS, PHRASES_NEG, vocab)
    n_train = int(0.8 * len(dataset_cls))
    n_val = len(dataset_cls) - n_train
    train_cls, val_cls = torch.utils.data.random_split(dataset_cls, [n_train, n_val])
    train_loader_cls = DataLoader(train_cls, batch_size=32, shuffle=True)
    val_loader_cls = DataLoader(val_cls, batch_size=32)

    print("\n" + "=" * 55)
    print("ENTRAÎNEMENT RNN / LSTM / GRU (sentiment)")
    print("=" * 55)

    historiques = {}
    resultats = {}
    for nom_modele, classe_modele in [("RNN", MonRNN), ("LSTM", MonLSTM), ("GRU", MonGRU)]:
        print(f"\n--- {nom_modele} ---")
        model = classe_modele(len(vocab)).to(device)
        inspecter_modele(model, nom_modele)
        historique = entrainer_modele_cls(
            model,
            train_loader_cls,
            val_loader_cls,
            device,
            n_epochs=20,
            nom=nom_modele.lower(),
        )
        historiques[nom_modele] = historique
        resultats[nom_modele] = max(historique["val_acc"])

    tracer_courbes(
        list(historiques.values()),
        list(historiques.keys()),
        cle_y="val_acc",
        titre="Accuracy — RNN vs LSTM vs GRU",
        fichier="comparaison_rnn_acc",
    )
    tracer_courbes(
        list(historiques.values()),
        list(historiques.keys()),
        cle_y="val_ppl",
        titre="Perplexité — RNN vs LSTM vs GRU",
        fichier="comparaison_rnn_ppl",
    )
    tracer_comparaison_modeles(resultats)
    tracer_effet_clipping(train_loader_cls, len(vocab), device)

    print("\n" + "=" * 55)
    print("ENTRAÎNEMENT SEQ2SEQ")
    print("=" * 55)

    dataset_s2s = DatasetSeq2Seq(toutes_phrases, vocab)
    n_train_s2s = int(0.8 * len(dataset_s2s))
    n_val_s2s = len(dataset_s2s) - n_train_s2s
    train_s2s, val_s2s = torch.utils.data.random_split(dataset_s2s, [n_train_s2s, n_val_s2s])
    train_loader_s2s = DataLoader(train_s2s, batch_size=32, shuffle=True)
    val_loader_s2s = DataLoader(val_s2s, batch_size=32)

    encodeur = Encodeur(len(vocab), embed_dim=64, hidden_size=128, n_layers=2)
    decodeur = Decodeur(len(vocab), embed_dim=64, hidden_size=128, n_layers=2)
    s2s_model = Seq2Seq(
        encodeur,
        decodeur,
        token_bos=vocab.BOS,
        token_eos=vocab.EOS,
        device=device,
    ).to(device)

    historique_s2s = entrainer_seq2seq(
        s2s_model,
        train_loader_s2s,
        val_loader_s2s,
        device,
        n_epochs=20,
    )
    tracer_courbes(
        [historique_s2s],
        ["Seq2Seq"],
        cle_y="val_ppl",
        titre="Perplexité Seq2Seq",
        fichier="seq2seq_ppl",
    )

    print("\n" + "=" * 55)
    print("COMPARAISON GLOUTON vs BEAM SEARCH")
    print("=" * 55)

    s2s_model.load_state_dict(
        torch.load(MODELES_DIR / "seq2seq_meilleur.params", map_location=device)
    )
    exemple_src = train_s2s[0][0].unsqueeze(0).to(device)
    comparer_decodages(s2s_model, exemple_src, vocab.token_to_idx)

    print("\n" + "=" * 55)
    print("ÉVALUATION BLEU")
    print("=" * 55)
    evaluer_bleu(s2s_model, val_loader_s2s, vocab.token_to_idx, beam_width=3, n_exemples=50)

    print("\nPartie III terminée !")