import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm.auto import tqdm
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from config import *
from data_utils import Vocabulary, TranslationDataset, make_collate_fn, PAD_TOKEN
from model import Encoder, Decoder, Seq2Seq


def build_model(hi_vocab, en_vocab, device):
    encoder = Encoder(len(hi_vocab), EMBEDDING_DIM, HIDDEN_DIM, NUM_LAYERS, DROPOUT, hi_vocab.stoi[PAD_TOKEN])
    decoder = Decoder(len(en_vocab), EMBEDDING_DIM, HIDDEN_DIM, NUM_LAYERS, DROPOUT, en_vocab.stoi[PAD_TOKEN])
    return Seq2Seq(encoder, decoder, device).to(device)


def train_epoch(model, loader, optimizer, criterion, device):
    model.train(); total = 0.0
    for src, lengths, trg in tqdm(loader, desc="Training", leave=False):
        src, trg = src.to(device), trg.to(device)
        optimizer.zero_grad()
        out = model(src, lengths, trg, TEACHER_FORCING_RATIO)
        out_dim = out.shape[-1]
        loss = criterion(out[:, 1:, :].reshape(-1, out_dim), trg[:, 1:].reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        optimizer.step(); total += loss.item()
    return total / len(loader)


@torch.no_grad()
def valid_epoch(model, loader, criterion, device):
    model.eval(); total = 0.0
    for src, lengths, trg in tqdm(loader, desc="Validation", leave=False):
        src, trg = src.to(device), trg.to(device)
        out = model(src, lengths, trg, 0.0)
        out_dim = out.shape[-1]
        total += criterion(out[:, 1:, :].reshape(-1, out_dim), trg[:, 1:].reshape(-1)).item()
    return total / len(loader)


def main():
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)
    if not TRAIN_CSV.exists():
        raise FileNotFoundError("Run first: python 01_prepare_data.py")

    train_df, val_df = pd.read_csv(TRAIN_CSV), pd.read_csv(VAL_CSV)
    hi_vocab, en_vocab = Vocabulary.load(HI_VOCAB_JSON), Vocabulary.load(EN_VOCAB_JSON)
    collate = make_collate_fn(hi_vocab.stoi[PAD_TOKEN], en_vocab.stoi[PAD_TOKEN])
    train_loader = DataLoader(TranslationDataset(train_df, hi_vocab, en_vocab), batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate)
    val_loader = DataLoader(TranslationDataset(val_df, hi_vocab, en_vocab), batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate)

    model = build_model(hi_vocab, en_vocab, device)
    criterion = nn.CrossEntropyLoss(ignore_index=en_vocab.stoi[PAD_TOKEN])
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    print(f"Parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    print(f"Epochs={N_EPOCHS}, Batch={BATCH_SIZE}, LR={LEARNING_RATE}, Teacher forcing={TEACHER_FORCING_RATIO}")

    history = []; best_val = float("inf")
    for epoch in range(1, N_EPOCHS + 1):
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device)
        val_loss = valid_epoch(model, val_loader, criterion, device)
        history.append({"epoch": epoch, "training_loss": train_loss, "validation_loss": val_loss})
        print(f"Epoch {epoch:02d}/{N_EPOCHS} | Train Loss {train_loss:.4f} | Validation Loss {val_loss:.4f}")
        if val_loss < best_val:
            best_val = val_loss
            torch.save({"model_state_dict": model.state_dict(), "best_val_loss": best_val, "epoch": epoch}, MODEL_PATH)

    h = pd.DataFrame(history); h.to_csv(TRAINING_HISTORY_CSV, index=False)
    plt.figure(figsize=(8,5)); plt.plot(h.epoch, h.training_loss, marker="o", label="Training Loss"); plt.plot(h.epoch, h.validation_loss, marker="o", label="Validation Loss")
    plt.xlabel("Epoch"); plt.ylabel("Cross-Entropy Loss"); plt.title("Training and Validation Loss"); plt.legend(); plt.grid(alpha=.3); plt.tight_layout(); plt.savefig(LOSS_CURVE_PNG, dpi=200); plt.close()
    print(f"\nTRAINING COMPLETE | Best validation loss: {best_val:.4f}")
    print("Model:", MODEL_PATH); print("Loss plot:", LOSS_CURVE_PNG)


if __name__ == "__main__":
    main()
