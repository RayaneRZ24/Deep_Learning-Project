# ============================================================
# PARTIE III — FICHIER 3 : Décodage glouton et beam search
# ============================================================

import math
from collections import Counter

import torch


def _idx_to_token(token_to_idx):
    return {idx: token for token, idx in token_to_idx.items()}


def _tokens_vers_texte(tokens, idx_to_token, token_to_idx):
    tokens_speciaux = {
        token_to_idx.get('<pad>'),
        token_to_idx.get('<bos>'),
        token_to_idx.get('<eos>'),
    }
    mots = []
    for token in tokens:
        token = int(token)
        if token in tokens_speciaux:
            continue
        mots.append(idx_to_token.get(token, '<unk>'))
    return ' '.join(mots)


def decoder_glouton(model, src, token_to_idx, max_len=20):
    idx_to_token = _idx_to_token(token_to_idx)
    tokens = model.traduire(src, max_len=max_len)
    return [
        _tokens_vers_texte(sequence.tolist(), idx_to_token, token_to_idx)
        for sequence in tokens
    ]


def beam_search(model, src, token_to_idx, beam_width=3, max_len=20):
    if src.shape[0] != 1:
        raise ValueError('beam_search attend un batch de taille 1.')

    bos = token_to_idx['<bos>']
    eos = token_to_idx['<eos>']
    idx_to_token = _idx_to_token(token_to_idx)

    model.eval()
    with torch.no_grad():
        _, hidden = model.encodeur(src)
        beams = [([bos], 0.0, hidden)]

        for _ in range(max_len):
            new_beams = []
            all_finished = True

            for sequence, score, hidden_state in beams:
                last_token = sequence[-1]
                if last_token == eos:
                    new_beams.append((sequence, score, hidden_state))
                    continue

                all_finished = False
                input_token = torch.tensor([last_token], device=src.device)
                logits, next_hidden = model.decodeur(input_token, hidden_state)
                log_probs = torch.log_softmax(logits, dim=1)
                top_scores, top_indices = torch.topk(log_probs, beam_width, dim=1)

                for log_score, token in zip(top_scores[0], top_indices[0]):
                    new_beams.append((
                        sequence + [int(token.item())],
                        score + float(log_score.item()),
                        next_hidden.clone(),
                    ))

            beams = sorted(
                new_beams,
                key=lambda item: item[1] / max(len(item[0]), 1),
                reverse=True,
            )[:beam_width]

            if all_finished:
                break

    return _tokens_vers_texte(beams[0][0], idx_to_token, token_to_idx)


def score_bleu(reference, prediction, max_n=4):
    ref_tokens = reference.split()
    pred_tokens = prediction.split()

    if not pred_tokens:
        return 0.0

    ordre_max = min(max_n, len(ref_tokens), len(pred_tokens))
    if ordre_max == 0:
        return 0.0

    precisions = []
    for n in range(1, ordre_max + 1):

        ref_ngrams = Counter(
            tuple(ref_tokens[i:i + n]) for i in range(len(ref_tokens) - n + 1)
        )
        pred_ngrams = Counter(
            tuple(pred_tokens[i:i + n]) for i in range(len(pred_tokens) - n + 1)
        )

        overlap = sum(
            min(count, ref_ngrams[ngram])
            for ngram, count in pred_ngrams.items()
        )
        total = sum(pred_ngrams.values())
        precisions.append(overlap / total if total else 0.0)

    if min(precisions) == 0.0:
        return 0.0

    log_precision = sum(math.log(value) for value in precisions) / ordre_max
    brevity_penalty = (
        1.0
        if len(pred_tokens) > len(ref_tokens)
        else math.exp(1 - len(ref_tokens) / max(len(pred_tokens), 1))
    )
    return brevity_penalty * math.exp(log_precision)


def evaluer_bleu(model, loader, token_to_idx, beam_width=3, n_exemples=50):
    idx_to_token = _idx_to_token(token_to_idx)
    scores = []
    vus = 0

    for src, tgt in loader:
        for index in range(src.shape[0]):
            if vus >= n_exemples:
                break

            exemple_src = src[index:index + 1].to(model.device)
            reference = _tokens_vers_texte(tgt[index].tolist(), idx_to_token, token_to_idx)
            prediction = beam_search(model, exemple_src, token_to_idx, beam_width=beam_width)
            scores.append(score_bleu(reference, prediction))
            vus += 1

        if vus >= n_exemples:
            break

    score_moyen = sum(scores) / len(scores) if scores else 0.0
    print(f"BLEU moyen sur {len(scores)} exemples : {score_moyen:.4f}")
    return score_moyen


def comparer_decodages(model, src, token_to_idx, max_len=20, beam_width=3):
    idx_to_token = _idx_to_token(token_to_idx)
    source = _tokens_vers_texte(src[0].detach().cpu().tolist(), idx_to_token, token_to_idx)
    sortie_gloutonne = decoder_glouton(model, src, token_to_idx, max_len=max_len)[0]
    sortie_beam = beam_search(model, src, token_to_idx, beam_width=beam_width, max_len=max_len)

    print(f"Source   : {source}")
    print(f"Glouton  : {sortie_gloutonne}")
    print(f"Beam {beam_width}: {sortie_beam}")
