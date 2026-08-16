import json
import random
import numpy as np
import pandas as pd
from tqdm.auto import tqdm
import torch
import sacrebleu

from config import *
from data_utils import Vocabulary, clean_hindi, tokenize, PAD_TOKEN, SOS_TOKEN, EOS_TOKEN
from model import Encoder, Decoder, Seq2Seq


def build_model(hi_vocab, en_vocab, device):
    encoder = Encoder(len(hi_vocab), EMBEDDING_DIM, HIDDEN_DIM, NUM_LAYERS, DROPOUT, hi_vocab.stoi[PAD_TOKEN])
    decoder = Decoder(len(en_vocab), EMBEDDING_DIM, HIDDEN_DIM, NUM_LAYERS, DROPOUT, en_vocab.stoi[PAD_TOKEN])
    return Seq2Seq(encoder, decoder, device).to(device)


@torch.no_grad()
def translate(sentence, model, hi_vocab, en_vocab, device, max_len=MAX_TARGET_TOKENS + 5):
    model.eval()
    tokens = tokenize(clean_hindi(sentence))[:MAX_SOURCE_TOKENS]
    if not tokens: return ""
    ids = [hi_vocab.token_to_id(t) for t in tokens]
    src = torch.tensor(ids, dtype=torch.long).unsqueeze(0).to(device)
    lengths = torch.tensor([len(ids)], dtype=torch.long)
    hidden, cell = model.encoder(src, lengths)
    current = torch.tensor([en_vocab.stoi[SOS_TOKEN]], dtype=torch.long, device=device)
    generated = []
    for _ in range(max_len):
        output, hidden, cell = model.decoder(current, hidden, cell)
        pred_id = output.argmax(dim=1).item()
        if pred_id == en_vocab.stoi[EOS_TOKEN]: break
        token = en_vocab.id_to_token(pred_id)
        if token not in {PAD_TOKEN, SOS_TOKEN}: generated.append(token)
        current = torch.tensor([pred_id], dtype=torch.long, device=device)
    return " ".join(generated)


def error_hint(reference, prediction):
    r, p = reference.split(), prediction.split(); hints = []
    if not p: hints.append("Missing translation")
    if "<unk>" in p: hints.append("Unknown word")
    if len(p) + 2 < len(r): hints.append("Possible missing words")
    if len(p) > len(r) + 3: hints.append("Possible repetition/extra words")
    if prediction != reference and not hints: hints.append("Check word choice/order/grammar manually")
    if prediction == reference: hints.append("Exact match")
    return "; ".join(hints)


def main():
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)
    if not MODEL_PATH.exists(): raise FileNotFoundError("Run first: python 02_train.py")

    test_df = pd.read_csv(TEST_CSV)
    hi_vocab, en_vocab = Vocabulary.load(HI_VOCAB_JSON), Vocabulary.load(EN_VOCAB_JSON)
    model = build_model(hi_vocab, en_vocab, device)
    checkpoint = torch.load(MODEL_PATH, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"]); model.eval()
    print(f"Loaded best model from epoch {checkpoint['epoch']} (validation loss {checkpoint['best_val_loss']:.4f})")

    print("\n1) Translating 20 unseen sentences...")
    sample = test_df.sample(n=min(N_DISPLAY_TRANSLATIONS, len(test_df)), random_state=SEED)
    rows = []
    for _, row in tqdm(sample.iterrows(), total=len(sample), desc="Translations"):
        pred = translate(row["hindi_clean"], model, hi_vocab, en_vocab, device)
        rows.append({"Hindi Input": row["hindi_clean"], "Reference Translation": row["english_clean"], "Model Prediction": pred, "Error Analysis Hint": error_hint(row["english_clean"], pred)})
    result20 = pd.DataFrame(rows); result20.to_csv(TRANSLATIONS_CSV, index=False, encoding="utf-8")
    print(result20.to_string(index=False))

    print("\n2) Computing BLEU on unseen test examples...")
    bleu_sample = test_df.sample(n=min(N_BLEU_SAMPLES, len(test_df)), random_state=SEED+1)
    references, predictions = [], []
    for _, row in tqdm(bleu_sample.iterrows(), total=len(bleu_sample), desc="BLEU"):
        predictions.append(translate(row["hindi_clean"], model, hi_vocab, en_vocab, device))
        references.append(row["english_clean"])
    bleu = sacrebleu.corpus_bleu(predictions, [references])
    accuracy = float(np.mean([p.strip() == r.strip() for p, r in zip(predictions, references)]))
    pd.DataFrame({"Reference Translation": references, "Model Prediction": predictions}).to_csv(BLEU_RESULTS_CSV, index=False, encoding="utf-8")
    metrics = {"best_checkpoint_epoch": int(checkpoint["epoch"]), "best_validation_loss": float(checkpoint["best_val_loss"]), "bleu_score": float(bleu.score), "exact_match_accuracy": accuracy, "bleu_test_sentences": len(references), "displayed_unseen_sentences": len(result20)}
    with open(METRICS_JSON, "w", encoding="utf-8") as f: json.dump(metrics, f, indent=2)
    print(f"\nBLEU Score: {bleu.score:.2f}"); print(f"Exact-Match Accuracy: {accuracy*100:.2f}%")
    print("\nEVALUATION COMPLETE")
    print("20 translations:", TRANSLATIONS_CSV); print("Metrics:", METRICS_JSON)


if __name__ == "__main__":
    main()
