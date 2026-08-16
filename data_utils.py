import json
import re
import unicodedata
from collections import Counter

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

from config import SPECIAL_TOKENS

PAD_TOKEN, UNK_TOKEN, SOS_TOKEN, EOS_TOKEN = SPECIAL_TOKENS


def clean_english(text):
    text = unicodedata.normalize("NFKC", str(text)).lower().strip()
    text = re.sub(r"[^a-z'\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def clean_hindi(text):
    text = unicodedata.normalize("NFC", str(text)).strip()
    text = re.sub(r"[^\u0900-\u097F\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def tokenize(text):
    return text.split()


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
        words = [w for w, f in counter.most_common() if f >= self.min_freq]
        if self.max_size is not None:
            words = words[: max(0, self.max_size - len(SPECIAL_TOKENS))]
        self.itos = SPECIAL_TOKENS + words
        self.stoi = {w: i for i, w in enumerate(self.itos)}

    def __len__(self):
        return len(self.itos)

    def token_to_id(self, token):
        return self.stoi.get(token, self.stoi[UNK_TOKEN])

    def id_to_token(self, idx):
        return self.itos[idx] if 0 <= idx < len(self.itos) else UNK_TOKEN

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"max_size": self.max_size, "min_freq": self.min_freq, "itos": self.itos}, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        vocab = cls(data.get("max_size"), data.get("min_freq", 1))
        vocab.itos = data["itos"]
        vocab.stoi = {w: i for i, w in enumerate(vocab.itos)}
        return vocab


class TranslationDataset(Dataset):
    def __init__(self, dataframe, hi_vocab, en_vocab):
        self.df = dataframe.reset_index(drop=True)
        self.hi_vocab = hi_vocab
        self.en_vocab = en_vocab

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        src_ids = [self.hi_vocab.token_to_id(t) for t in tokenize(row["hindi_clean"])]
        trg_ids = [self.en_vocab.stoi[SOS_TOKEN]] + [self.en_vocab.token_to_id(t) for t in tokenize(row["english_clean"])] + [self.en_vocab.stoi[EOS_TOKEN]]
        return torch.tensor(src_ids, dtype=torch.long), torch.tensor(trg_ids, dtype=torch.long)


def make_collate_fn(hi_pad_idx, en_pad_idx):
    def collate_batch(batch):
        src_batch, trg_batch = zip(*batch)
        src_lengths = torch.tensor([len(x) for x in src_batch], dtype=torch.long)
        src_padded = pad_sequence(src_batch, batch_first=True, padding_value=hi_pad_idx)
        trg_padded = pad_sequence(trg_batch, batch_first=True, padding_value=en_pad_idx)
        return src_padded, src_lengths, trg_padded
    return collate_batch
