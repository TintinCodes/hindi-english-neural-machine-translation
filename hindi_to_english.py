import nbformat as nbf
from pathlib import Path
import ast, re, textwrap

out_path = Path("/mnt/data/NLP_Assignment2_Hindi_to_English_NMT.ipynb")

nb = nbf.v4.new_notebook()
cells = []

def md(text):
    cells.append(nbf.v4.new_markdown_cell(textwrap.dedent(text).strip()))

def code(text):
    cells.append(nbf.v4.new_code_cell(textwrap.dedent(text).strip()))

md(r"""
# NLP Assignment 2 — Neural Machine Translation using Encoder–Decoder LSTM

**Language pair chosen:** Hindi → English  
**Dataset:** AI4Bharat Samanantar  
**Architecture:** Encoder–Decoder with LSTM  
**Framework:** PyTorch

## Problem Statement
The objective is to build a Neural Machine Translation (NMT) system that translates Hindi sentences into English using an Encoder–Decoder architecture.

The assignment requires:
1. Dataset preparation and preprocessing
2. Encoder–Decoder model design
3. Training using Teacher Forcing, Cross-Entropy Loss and Adam
4. Translation of at least 20 unseen sentences and BLEU evaluation
5. Analysis, limitations and one suggested improvement

> **Important dataset detail:** In Samanantar, `src` contains English and `tgt` contains the Indic-language sentence. Because this assignment uses **Hindi → English**, this notebook intentionally uses `tgt` as the model input and `src` as the model output.

**Dataset:** https://huggingface.co/datasets/ai4bharat/samanantar
""")

md(r"""
## 0. Environment Setup

This notebook is designed to run in **Google Colab**. A GPU is recommended.

The Samanantar corpus is very large, so we use Hugging Face **streaming mode** and train on a manageable subset instead of downloading the complete corpus.
""")

code(r"""
!pip -q install datasets sacrebleu pandas matplotlib tqdm
""")

code(r"""
import re
import random
import unicodedata
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm.auto import tqdm

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence

from datasets import load_dataset
import sacrebleu

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", DEVICE)
""")

md(r"""
# Task 1 — Dataset Preparation

### Dataset
We use the **Hindi (`hi`) configuration** of AI4Bharat Samanantar.

Samanantar is a parallel corpus: every Hindi sentence has a corresponding English sentence.

### Preprocessing performed
- English text is converted to lowercase.
- Unnecessary punctuation/symbols are removed.
- Hindi and English sentences are tokenized using whitespace after cleaning.
- Separate Hindi and English vocabularies are created.
- Tokens are converted into integer IDs.
- Special tokens are added:
  - `<pad>`: padding
  - `<unk>`: unknown word
  - `<sos>`: start of target sentence
  - `<eos>`: end of target sentence
- Padding is applied inside each batch so that sequences in the same batch have equal length.

To keep the assignment practical, only a subset of the complete corpus is used.
""")

code(r"""
# ---------------------------
# Assignment configuration
# ---------------------------

LANGUAGE_CONFIG = "hi"

# Increase this if you have a stronger GPU and want more training data.
NUM_RAW_SAMPLES = 20000

# Long sentences make a basic LSTM model much harder to train.
MAX_SOURCE_TOKENS = 20
MAX_TARGET_TOKENS = 20

# Vocabulary caps keep the final Softmax layer manageable.
MAX_HI_VOCAB = 12000
MAX_EN_VOCAB = 10000
MIN_FREQ = 2

BATCH_SIZE = 64
EMBEDDING_DIM = 256
HIDDEN_DIM = 512
NUM_LAYERS = 1
DROPOUT = 0.30
LEARNING_RATE = 0.001
N_EPOCHS = 10
TEACHER_FORCING_RATIO = 0.50

print("Configuration loaded.")
""")

code(r"""
# Stream a shuffled subset of Samanantar.
# Official dataset fields:
#   src -> English
#   tgt -> Indic language (Hindi for config='hi')
#
# Therefore:
#   Hindi input  = example["tgt"]
#   English output = example["src"]

stream = load_dataset(
    "ai4bharat/samanantar",
    LANGUAGE_CONFIG,
    split="train",
    streaming=True
)

stream = stream.shuffle(seed=SEED, buffer_size=10000)
sample_stream = stream.take(NUM_RAW_SAMPLES)

rows = []
for ex in tqdm(sample_stream, total=NUM_RAW_SAMPLES, desc="Loading sentence pairs"):
    english = ex.get("src")
    hindi = ex.get("tgt")

    if isinstance(english, str) and isinstance(hindi, str):
        rows.append({
            "hindi": hindi,
            "english": english
        })

df = pd.DataFrame(rows)

print("Loaded pairs:", len(df))
display(df.head())
""")

code(r"""
def clean_english(text):
    """
    Lowercase English and keep alphabetic characters, apostrophes and spaces.
    """
    text = unicodedata.normalize("NFKC", str(text)).lower().strip()
    text = re.sub(r"[^a-z'\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def clean_hindi(text):
    """
    Normalize Hindi text and retain Devanagari characters and spaces.
    Hindi does not have uppercase/lowercase distinction.
    """
    text = unicodedata.normalize("NFC", str(text)).strip()
    text = re.sub(r"[^\u0900-\u097F\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize(text):
    return text.split()


df["hindi_clean"] = df["hindi"].apply(clean_hindi)
df["english_clean"] = df["english"].apply(clean_english)

# Remove empty rows.
df = df[
    (df["hindi_clean"].str.len() > 0) &
    (df["english_clean"].str.len() > 0)
].copy()

# Token counts are used to remove very long examples.
df["hi_len"] = df["hindi_clean"].apply(lambda x: len(tokenize(x)))
df["en_len"] = df["english_clean"].apply(lambda x: len(tokenize(x)))

df = df[
    (df["hi_len"] >= 1) &
    (df["en_len"] >= 1) &
    (df["hi_len"] <= MAX_SOURCE_TOKENS) &
    (df["en_len"] <= MAX_TARGET_TOKENS)
].reset_index(drop=True)

print("Pairs after cleaning/filtering:", len(df))
display(df[["hindi_clean", "english_clean", "hi_len", "en_len"]].head(10))
""")

code(r"""
# ---------------------------
# Train / validation / test split
# 80% / 10% / 10%
# ---------------------------

df = df.sample(frac=1, random_state=SEED).reset_index(drop=True)

n_total = len(df)
n_train = int(0.80 * n_total)
n_val = int(0.10 * n_total)

train_df = df.iloc[:n_train].reset_index(drop=True)
val_df = df.iloc[n_train:n_train+n_val].reset_index(drop=True)
test_df = df.iloc[n_train+n_val:].reset_index(drop=True)

print(f"Train:      {len(train_df)}")
print(f"Validation: {len(val_df)}")
print(f"Test:       {len(test_df)}")
""")

code(r"""
SPECIAL_TOKENS = ["<pad>", "<unk>", "<sos>", "<eos>"]
PAD_TOKEN, UNK_TOKEN, SOS_TOKEN, EOS_TOKEN = SPECIAL_TOKENS


class Vocabulary:
    def __init__(self, max_size=None, min_freq=1):
        self.max_size = max_size
        self.min_freq = min_freq
        self.itos = []
        self.stoi = {}

    def build(self, tokenized_sentences):
        counter = Counter()

        for tokens in tokenized_sentences:
            counter.update(tokens)

        # Reserve the first IDs for special tokens.
        vocab_words = [
            word for word, freq in counter.most_common()
            if freq >= self.min_freq
        ]

        if self.max_size is not None:
            available_slots = max(0, self.max_size - len(SPECIAL_TOKENS))
            vocab_words = vocab_words[:available_slots]

        self.itos = SPECIAL_TOKENS + vocab_words
        self.stoi = {word: idx for idx, word in enumerate(self.itos)}

    def __len__(self):
        return len(self.itos)

    def token_to_id(self, token):
        return self.stoi.get(token, self.stoi[UNK_TOKEN])

    def id_to_token(self, idx):
        if 0 <= idx < len(self.itos):
            return self.itos[idx]
        return UNK_TOKEN


# IMPORTANT:
# Vocabularies are built ONLY on training data to avoid leaking
# information from validation/test sets.

hi_vocab = Vocabulary(max_size=MAX_HI_VOCAB, min_freq=MIN_FREQ)
en_vocab = Vocabulary(max_size=MAX_EN_VOCAB, min_freq=MIN_FREQ)

hi_vocab.build(train_df["hindi_clean"].apply(tokenize))
en_vocab.build(train_df["english_clean"].apply(tokenize))

HI_PAD_IDX = hi_vocab.stoi[PAD_TOKEN]
EN_PAD_IDX = en_vocab.stoi[PAD_TOKEN]
EN_SOS_IDX = en_vocab.stoi[SOS_TOKEN]
EN_EOS_IDX = en_vocab.stoi[EOS_TOKEN]

print("Hindi vocabulary size :", len(hi_vocab))
print("English vocabulary size:", len(en_vocab))
print("\nFirst Hindi tokens:", hi_vocab.itos[:20])
print("First English tokens:", en_vocab.itos[:20])
""")

code(r"""
# Demonstrate token -> integer conversion.

example_hindi = train_df.loc[0, "hindi_clean"]
example_english = train_df.loc[0, "english_clean"]

hi_tokens = tokenize(example_hindi)
en_tokens = tokenize(example_english)

hi_ids = [hi_vocab.token_to_id(tok) for tok in hi_tokens]
en_ids = (
    [EN_SOS_IDX]
    + [en_vocab.token_to_id(tok) for tok in en_tokens]
    + [EN_EOS_IDX]
)

print("Hindi sentence :", example_hindi)
print("Hindi tokens   :", hi_tokens)
print("Hindi IDs      :", hi_ids)

print("\nEnglish sentence:", example_english)
print("English tokens  :", en_tokens)
print("English IDs     :", en_ids)
""")

code(r"""
class TranslationDataset(Dataset):
    def __init__(self, dataframe, hi_vocab, en_vocab):
        self.df = dataframe.reset_index(drop=True)
        self.hi_vocab = hi_vocab
        self.en_vocab = en_vocab

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        src_tokens = tokenize(row["hindi_clean"])
        trg_tokens = tokenize(row["english_clean"])

        src_ids = [
            self.hi_vocab.token_to_id(token)
            for token in src_tokens
        ]

        trg_ids = (
            [self.en_vocab.stoi[SOS_TOKEN]]
            + [self.en_vocab.token_to_id(token) for token in trg_tokens]
            + [self.en_vocab.stoi[EOS_TOKEN]]
        )

        return (
            torch.tensor(src_ids, dtype=torch.long),
            torch.tensor(trg_ids, dtype=torch.long)
        )


def collate_batch(batch):
    """
    Pad all source sentences and target sentences in a batch
    to equal lengths.
    """
    src_batch, trg_batch = zip(*batch)

    src_lengths = torch.tensor(
        [len(x) for x in src_batch],
        dtype=torch.long
    )

    src_padded = pad_sequence(
        src_batch,
        batch_first=True,
        padding_value=HI_PAD_IDX
    )

    trg_padded = pad_sequence(
        trg_batch,
        batch_first=True,
        padding_value=EN_PAD_IDX
    )

    return src_padded, src_lengths, trg_padded


train_dataset = TranslationDataset(train_df, hi_vocab, en_vocab)
val_dataset = TranslationDataset(val_df, hi_vocab, en_vocab)
test_dataset = TranslationDataset(test_df, hi_vocab, en_vocab)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    collate_fn=collate_batch
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    collate_fn=collate_batch
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    collate_fn=collate_batch
)

src_demo, src_len_demo, trg_demo = next(iter(train_loader))

print("Padded Hindi batch shape :", src_demo.shape)
print("Hindi lengths shape      :", src_len_demo.shape)
print("Padded English batch shape:", trg_demo.shape)
""")

md(r"""
# Task 2 — Encoder–Decoder Model Design

## Encoder
The encoder receives the Hindi sentence.

### 1. Embedding Layer
Integer word IDs do not contain semantic information by themselves. The embedding layer maps every Hindi token ID to a dense vector.

### 2. LSTM Layer
The LSTM reads the Hindi sequence and learns sequential/contextual information.

### 3. Hidden State and Cell State
The final hidden state and cell state summarize information learned from the input sentence. They are passed to the decoder to initialize translation generation.

## Decoder
The decoder generates the English translation one token at a time.

### 1. Embedding Layer
The current English input token is converted to an embedding vector.

### 2. LSTM Layer
The decoder LSTM uses the previous token together with the encoder/decoder hidden states to model the target sequence.

### 3. Dense / Linear + Softmax
The dense layer maps the decoder hidden representation to logits over the entire English vocabulary. During prediction, the token with the highest probability is selected.

> PyTorch's `CrossEntropyLoss` expects raw logits, so an explicit Softmax is not placed inside the model during training. Conceptually, Cross-Entropy applies the required log-softmax operation internally.
""")

code(r"""
class Encoder(nn.Module):
    def __init__(
        self,
        input_dim,
        embedding_dim,
        hidden_dim,
        num_layers=1,
        dropout=0.3,
        pad_idx=0
    ):
        super().__init__()

        self.embedding = nn.Embedding(
            input_dim,
            embedding_dim,
            padding_idx=pad_idx
        )

        self.dropout = nn.Dropout(dropout)

        self.lstm = nn.LSTM(
            embedding_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )

    def forward(self, src, src_lengths):
        # src: [batch_size, src_len]
        embedded = self.dropout(self.embedding(src))
        # embedded: [batch_size, src_len, embedding_dim]

        # Packing prevents the encoder from treating padding as real tokens.
        packed = pack_padded_sequence(
            embedded,
            src_lengths.cpu(),
            batch_first=True,
            enforce_sorted=False
        )

        _, (hidden, cell) = self.lstm(packed)

        # hidden/cell: [num_layers, batch_size, hidden_dim]
        return hidden, cell


class Decoder(nn.Module):
    def __init__(
        self,
        output_dim,
        embedding_dim,
        hidden_dim,
        num_layers=1,
        dropout=0.3,
        pad_idx=0
    ):
        super().__init__()

        self.output_dim = output_dim

        self.embedding = nn.Embedding(
            output_dim,
            embedding_dim,
            padding_idx=pad_idx
        )

        self.dropout = nn.Dropout(dropout)

        self.lstm = nn.LSTM(
            embedding_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )

        self.fc_out = nn.Linear(hidden_dim, output_dim)

    def forward(self, input_token, hidden, cell):
        # input_token: [batch_size]
        input_token = input_token.unsqueeze(1)
        # [batch_size, 1]

        embedded = self.dropout(self.embedding(input_token))
        # [batch_size, 1, embedding_dim]

        output, (hidden, cell) = self.lstm(
            embedded,
            (hidden, cell)
        )

        # output: [batch_size, 1, hidden_dim]
        prediction = self.fc_out(output.squeeze(1))
        # prediction: [batch_size, output_dim]

        return prediction, hidden, cell
""")

code(r"""
class Seq2Seq(nn.Module):
    def __init__(self, encoder, decoder, device):
        super().__init__()

        self.encoder = encoder
        self.decoder = decoder
        self.device = device

    def forward(
        self,
        src,
        src_lengths,
        trg,
        teacher_forcing_ratio=0.5
    ):
        """
        src: [batch_size, src_len]
        trg: [batch_size, trg_len]

        Teacher forcing:
        Sometimes feed the correct previous English token to the decoder;
        otherwise feed the model's own previous prediction.
        """

        batch_size = src.shape[0]
        trg_len = trg.shape[1]
        trg_vocab_size = self.decoder.output_dim

        outputs = torch.zeros(
            batch_size,
            trg_len,
            trg_vocab_size,
            device=self.device
        )

        hidden, cell = self.encoder(src, src_lengths)

        # First decoder input is <sos>.
        input_token = trg[:, 0]

        for t in range(1, trg_len):
            output, hidden, cell = self.decoder(
                input_token,
                hidden,
                cell
            )

            outputs[:, t, :] = output

            use_teacher_forcing = (
                random.random() < teacher_forcing_ratio
            )

            top1 = output.argmax(dim=1)

            input_token = (
                trg[:, t]
                if use_teacher_forcing
                else top1
            )

        return outputs
""")

code(r"""
encoder = Encoder(
    input_dim=len(hi_vocab),
    embedding_dim=EMBEDDING_DIM,
    hidden_dim=HIDDEN_DIM,
    num_layers=NUM_LAYERS,
    dropout=DROPOUT,
    pad_idx=HI_PAD_IDX
)

decoder = Decoder(
    output_dim=len(en_vocab),
    embedding_dim=EMBEDDING_DIM,
    hidden_dim=HIDDEN_DIM,
    num_layers=NUM_LAYERS,
    dropout=DROPOUT,
    pad_idx=EN_PAD_IDX
)

model = Seq2Seq(
    encoder,
    decoder,
    DEVICE
).to(DEVICE)

print(model)

trainable_params = sum(
    p.numel() for p in model.parameters()
    if p.requires_grad
)

print(f"\nTrainable parameters: {trainable_params:,}")
""")

md(r"""
# Task 3 — Model Training

The assignment requires:

- **Teacher Forcing:** the correct previous English token is sometimes supplied to the decoder during training.
- **Cross-Entropy Loss:** measures how well the predicted vocabulary distribution matches the correct next word.
- **Adam Optimizer:** updates model parameters using gradients.

### Training configuration used
The notebook records:
- Number of epochs
- Batch size
- Learning rate
- Training loss
- Validation loss

A training/validation loss graph is generated after training.
""")

code(r"""
# Ignore <pad> tokens when calculating loss.
criterion = nn.CrossEntropyLoss(ignore_index=EN_PAD_IDX)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)


def train_one_epoch(
    model,
    loader,
    optimizer,
    criterion,
    teacher_forcing_ratio,
    clip=1.0
):
    model.train()
    total_loss = 0.0

    for src, src_lengths, trg in tqdm(
        loader,
        desc="Training",
        leave=False
    ):
        src = src.to(DEVICE)
        trg = trg.to(DEVICE)

        optimizer.zero_grad()

        output = model(
            src,
            src_lengths,
            trg,
            teacher_forcing_ratio=teacher_forcing_ratio
        )

        # Ignore time step 0 because it corresponds to <sos>.
        output_dim = output.shape[-1]

        output = output[:, 1:, :].reshape(-1, output_dim)
        trg_gold = trg[:, 1:].reshape(-1)

        loss = criterion(output, trg_gold)

        loss.backward()

        # Gradient clipping helps prevent exploding gradients in RNNs.
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip)

        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(loader)


@torch.no_grad()
def evaluate_loss(model, loader, criterion):
    model.eval()
    total_loss = 0.0

    for src, src_lengths, trg in tqdm(
        loader,
        desc="Validation",
        leave=False
    ):
        src = src.to(DEVICE)
        trg = trg.to(DEVICE)

        # No teacher forcing during validation.
        output = model(
            src,
            src_lengths,
            trg,
            teacher_forcing_ratio=0.0
        )

        output_dim = output.shape[-1]

        output = output[:, 1:, :].reshape(-1, output_dim)
        trg_gold = trg[:, 1:].reshape(-1)

        loss = criterion(output, trg_gold)

        total_loss += loss.item()

    return total_loss / len(loader)
""")

code(r"""
train_losses = []
val_losses = []

best_val_loss = float("inf")

print("Training configuration")
print("----------------------")
print("Epochs               :", N_EPOCHS)
print("Batch size           :", BATCH_SIZE)
print("Learning rate        :", LEARNING_RATE)
print("Teacher forcing ratio:", TEACHER_FORCING_RATIO)

for epoch in range(1, N_EPOCHS + 1):
    train_loss = train_one_epoch(
        model,
        train_loader,
        optimizer,
        criterion,
        TEACHER_FORCING_RATIO
    )

    val_loss = evaluate_loss(
        model,
        val_loader,
        criterion
    )

    train_losses.append(train_loss)
    val_losses.append(val_loss)

    print(
        f"Epoch {epoch:02d}/{N_EPOCHS} | "
        f"Train Loss: {train_loss:.4f} | "
        f"Validation Loss: {val_loss:.4f}"
    )

    if val_loss < best_val_loss:
        best_val_loss = val_loss

        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "best_val_loss": best_val_loss,
                "epoch": epoch
            },
            "best_hindi_english_seq2seq.pt"
        )

print("\nBest validation loss:", round(best_val_loss, 4))
""")

code(r"""
# Plot training and validation loss.

plt.figure(figsize=(8, 5))
plt.plot(
    range(1, len(train_losses) + 1),
    train_losses,
    marker="o",
    label="Training Loss"
)
plt.plot(
    range(1, len(val_losses) + 1),
    val_losses,
    marker="o",
    label="Validation Loss"
)

plt.xlabel("Epoch")
plt.ylabel("Cross-Entropy Loss")
plt.title("Training and Validation Loss")
plt.legend()
plt.grid(alpha=0.3)
plt.show()
""")

code(r"""
# Reload the checkpoint with the best validation loss.

checkpoint = torch.load(
    "best_hindi_english_seq2seq.pt",
    map_location=DEVICE
)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

print(
    "Loaded best model from epoch:",
    checkpoint["epoch"]
)
print(
    "Best validation loss:",
    checkpoint["best_val_loss"]
)
""")

md(r"""
# Task 4 — Translation Evaluation

The model is evaluated on **unseen test sentences** that were never used for vocabulary learning, training, or validation.

We will:
1. Translate individual Hindi sentences using greedy decoding.
2. Translate at least 20 unseen test sentences.
3. Compare:
   - Hindi input
   - Reference English translation
   - Model prediction
4. Calculate BLEU score.
5. Calculate optional exact-match accuracy.
6. Discuss common error types.
""")

code(r"""
@torch.no_grad()
def translate_sentence(
    sentence,
    model,
    hi_vocab,
    en_vocab,
    max_output_len=MAX_TARGET_TOKENS + 5
):
    model.eval()

    cleaned = clean_hindi(sentence)
    src_tokens = tokenize(cleaned)

    if len(src_tokens) == 0:
        return ""

    src_ids = [
        hi_vocab.token_to_id(token)
        for token in src_tokens[:MAX_SOURCE_TOKENS]
    ]

    src_tensor = torch.tensor(
        src_ids,
        dtype=torch.long
    ).unsqueeze(0).to(DEVICE)

    src_lengths = torch.tensor(
        [len(src_ids)],
        dtype=torch.long
    )

    hidden, cell = model.encoder(
        src_tensor,
        src_lengths
    )

    input_token = torch.tensor(
        [en_vocab.stoi[SOS_TOKEN]],
        dtype=torch.long,
        device=DEVICE
    )

    generated_tokens = []

    for _ in range(max_output_len):
        output, hidden, cell = model.decoder(
            input_token,
            hidden,
            cell
        )

        predicted_id = output.argmax(dim=1).item()

        if predicted_id == en_vocab.stoi[EOS_TOKEN]:
            break

        predicted_token = en_vocab.id_to_token(predicted_id)

        if predicted_token not in {PAD_TOKEN, SOS_TOKEN}:
            generated_tokens.append(predicted_token)

        input_token = torch.tensor(
            [predicted_id],
            dtype=torch.long,
            device=DEVICE
        )

    return " ".join(generated_tokens)
""")

code(r"""
# Quick sanity-check on one unseen example.

sample_row = test_df.iloc[0]

print("Hindi input:")
print(sample_row["hindi_clean"])

print("\nReference English:")
print(sample_row["english_clean"])

print("\nModel prediction:")
print(
    translate_sentence(
        sample_row["hindi_clean"],
        model,
        hi_vocab,
        en_vocab
    )
)
""")

code(r"""
# ----------------------------------------------------
# Translate at least 20 unseen test sentences
# ----------------------------------------------------

N_DISPLAY_TRANSLATIONS = min(20, len(test_df))

sample_test = test_df.sample(
    n=N_DISPLAY_TRANSLATIONS,
    random_state=SEED
)

translation_rows = []

for _, row in tqdm(
    sample_test.iterrows(),
    total=len(sample_test),
    desc="Translating 20 unseen sentences"
):
    prediction = translate_sentence(
        row["hindi_clean"],
        model,
        hi_vocab,
        en_vocab
    )

    translation_rows.append({
        "Hindi Input": row["hindi_clean"],
        "Reference Translation": row["english_clean"],
        "Model Prediction": prediction
    })

translations_20 = pd.DataFrame(translation_rows)

display(translations_20)

# Save the table for the report/submission.
translations_20.to_csv(
    "20_unseen_translations.csv",
    index=False
)
""")

code(r"""
# ----------------------------------------------------
# BLEU evaluation on a larger unseen test sample
# ----------------------------------------------------

N_BLEU_SAMPLES = min(500, len(test_df))

bleu_test = test_df.sample(
    n=N_BLEU_SAMPLES,
    random_state=SEED + 1
)

references = []
predictions = []

for _, row in tqdm(
    bleu_test.iterrows(),
    total=len(bleu_test),
    desc="Computing BLEU"
):
    pred = translate_sentence(
        row["hindi_clean"],
        model,
        hi_vocab,
        en_vocab
    )

    predictions.append(pred)
    references.append(row["english_clean"])

bleu = sacrebleu.corpus_bleu(
    predictions,
    [references]
)

exact_match_accuracy = np.mean([
    pred.strip() == ref.strip()
    for pred, ref in zip(predictions, references)
])

print(f"BLEU Score: {bleu.score:.2f}")
print(
    f"Exact-Match Accuracy (optional): "
    f"{exact_match_accuracy * 100:.2f}%"
)
""")

code(r"""
# Save BLEU evaluation predictions for reproducibility.

bleu_results_df = pd.DataFrame({
    "Reference Translation": references,
    "Model Prediction": predictions
})

bleu_results_df.to_csv(
    "bleu_evaluation_predictions.csv",
    index=False
)

display(bleu_results_df.head(20))
""")

md(r"""
## Translation Error Analysis

A basic LSTM Encoder–Decoder can produce several types of errors:

### 1. Unknown words
Words that are absent from the training vocabulary are mapped to `<unk>`. Rare names, locations, technical terms, or infrequent Hindi words are especially likely to be affected.

### 2. Missing words
The decoder may stop too early or omit information from the Hindi sentence. This becomes more common for longer sentences because the complete source sentence must be represented by the encoder's final hidden/cell state.

### 3. Word-order mistakes
Hindi and English do not generally use the same word order. The model must learn this reordering only from examples, so a small training subset can produce awkward English ordering.

### 4. Incorrect grammar
The model may generate incorrect tense, articles, prepositions, subject–verb agreement, or singular/plural forms.

### 5. Repetition
Autoregressive decoders can sometimes repeat the same common token or phrase when they become uncertain.

**For the final report:** use the 20-sentence table above and identify 2–4 real examples from your model output that demonstrate these errors. Do not invent examples; refer to the actual predictions produced after training.
""")

code(r"""
def simple_error_hint(reference, prediction):
    """
    A lightweight heuristic to help inspect the 20 translations.
    These labels are only hints; final error analysis should be manual.
    """
    ref_tokens = reference.split()
    pred_tokens = prediction.split()

    hints = []

    if len(pred_tokens) == 0:
        hints.append("Missing translation")

    if UNK_TOKEN in pred_tokens:
        hints.append("Unknown word")

    if len(pred_tokens) + 2 < len(ref_tokens):
        hints.append("Possible missing words")

    if len(pred_tokens) > len(ref_tokens) + 3:
        hints.append("Possible repetition/extra words")

    if prediction != reference and not hints:
        hints.append("Check word choice/order/grammar")

    if prediction == reference:
        hints.append("Exact match")

    return "; ".join(hints)


translations_20["Error Analysis Hint"] = translations_20.apply(
    lambda row: simple_error_hint(
        row["Reference Translation"],
        row["Model Prediction"]
    ),
    axis=1
)

display(translations_20)

translations_20.to_csv(
    "20_unseen_translations_with_error_hints.csv",
    index=False
)
""")

md(r"""
# Task 5 — Analysis and Conclusion

## 1. Advantages of Encoder–Decoder models over Statistical Machine Translation

Statistical Machine Translation (SMT) depends heavily on separately designed components such as phrase tables, alignment models, translation probabilities and language models. An Encoder–Decoder neural model instead learns an end-to-end mapping from the source sentence to the target sentence.

Important advantages are:

- **End-to-end learning:** translation features are learned automatically from parallel data.
- **Better contextual representations:** embeddings and recurrent hidden states represent words using their surrounding context.
- **Less manual feature engineering:** explicit phrase tables and hand-designed translation rules are not required.
- **Better generalization:** neural representations can learn similarities between words and sentence patterns.
- **Single trainable architecture:** the encoder and decoder are optimized together for the translation objective.

## 2. Limitations observed in this translation system

The implemented model is intentionally simple and has several limitations:

- Only a relatively small subset of the full Samanantar corpus is used.
- A fixed vocabulary causes rare or unseen words to become `<unk>`.
- Word-level tokenization cannot handle unseen words as effectively as subword tokenization.
- The encoder passes only its final hidden and cell states to the decoder, creating an information bottleneck.
- Translation quality usually decreases for longer or syntactically complex sentences.
- Greedy decoding always chooses the highest-probability next word and may miss a better complete translation.
- Hindi and English have different grammatical structures and word orders, which are difficult to learn from limited data.

The exact BLEU score and the concrete error examples should be reported from the executed notebook.

## 3. Suggested improvement — Attention Mechanism

A useful improvement would be to add an **Attention Mechanism**.

In the current architecture, the decoder primarily depends on the encoder's final hidden and cell states. This forces the encoder to compress the whole Hindi sentence into a fixed-size representation.

With attention, the decoder can examine the encoder representation of different source positions while generating each English word. For example, when generating a particular English word, the decoder can assign higher attention weight to the most relevant Hindi words.

Expected benefits include:

- better handling of long sentences,
- fewer missing words,
- improved source–target alignment,
- better reordering between Hindi and English,
- higher translation quality and potentially a better BLEU score.

A Transformer could be considered as a further improvement because it uses self-attention throughout the encoder and decoder and avoids recurrent processing.
""")

md(r"""
# Final Assignment Summary

After executing the notebook, report the following values from your own run:

| Item | Value |
|---|---|
| Language pair | Hindi → English |
| Dataset | AI4Bharat Samanantar |
| Architecture | LSTM Encoder–Decoder |
| Training pairs | See printed train split |
| Validation pairs | See printed validation split |
| Test pairs | See printed test split |
| Epochs | 10 |
| Batch size | 64 |
| Learning rate | 0.001 |
| Optimizer | Adam |
| Loss | Cross-Entropy |
| Teacher forcing ratio | 0.50 |
| Best validation loss | **Copy from training output** |
| BLEU score | **Copy from BLEU output** |
| Exact-match accuracy (optional) | **Copy from output** |

## Files generated by this notebook
- `best_hindi_english_seq2seq.pt`
- `20_unseen_translations.csv`
- `20_unseen_translations_with_error_hints.csv`
- `bleu_evaluation_predictions.csv`

These outputs can be used directly while preparing the final PDF report.
""")

# Notebook metadata
nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3"
    },
    "language_info": {
        "name": "python",
        "version": "3"
    },
    "colab": {
        "name": out_path.name,
        "provenance": []
    }
}

# Validate syntax of Python code cells, ignoring shell/magic commands.
syntax_issues = []
for i, c in enumerate(cells):
    if c.cell_type != "code":
        continue
    src_lines = c.source.splitlines()
    py_lines = [
        line for line in src_lines
        if not line.lstrip().startswith(("!", "%"))
    ]
    src = "\n".join(py_lines).strip()
    if not src:
        continue
    try:
        ast.parse(src)
    except SyntaxError as e:
        syntax_issues.append((i, str(e)))

if syntax_issues:
    raise RuntimeError(f"Syntax issues found: {syntax_issues}")

nbf.write(nb, out_path)

print(f"Created: {out_path}")
print(f"Notebook cells: {len(cells)}")
print("Syntax validation: PASSED")
