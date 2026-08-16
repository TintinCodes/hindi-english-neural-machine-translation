import random
import numpy as np
import pandas as pd
import torch
from datasets import load_dataset
from tqdm.auto import tqdm

from config import *
from data_utils import clean_english, clean_hindi, tokenize, Vocabulary


def main():
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("1) Streaming Samanantar Hindi-English data...")
    print("   Samanantar uses src=English and tgt=Hindi for config='hi'.")
    stream = load_dataset(DATASET_NAME, LANGUAGE_CONFIG, split="train", streaming=True)
    stream = stream.shuffle(seed=SEED, buffer_size=10000).take(NUM_RAW_SAMPLES)

    rows = []
    for ex in tqdm(stream, total=NUM_RAW_SAMPLES, desc="Loading pairs"):
        english, hindi = ex.get("src"), ex.get("tgt")
        if isinstance(english, str) and isinstance(hindi, str):
            rows.append({"hindi": hindi, "english": english})

    df = pd.DataFrame(rows)
    print("Raw usable pairs:", len(df))

    print("\n2) Cleaning and tokenizing...")
    df["hindi_clean"] = df["hindi"].apply(clean_hindi)
    df["english_clean"] = df["english"].apply(clean_english)
    df = df[(df["hindi_clean"].str.len() > 0) & (df["english_clean"].str.len() > 0)].copy()
    df["hi_len"] = df["hindi_clean"].apply(lambda x: len(tokenize(x)))
    df["en_len"] = df["english_clean"].apply(lambda x: len(tokenize(x)))
    df = df[(df.hi_len.between(1, MAX_SOURCE_TOKENS)) & (df.en_len.between(1, MAX_TARGET_TOKENS))].reset_index(drop=True)
    if len(df) < 100:
        raise RuntimeError("Too few rows after filtering. Increase NUM_RAW_SAMPLES in config.py.")
    print("Pairs after filtering:", len(df))

    print("\n3) Creating train/validation/test split...")
    df = df.sample(frac=1, random_state=SEED).reset_index(drop=True)
    n_train = int(TRAIN_RATIO * len(df)); n_val = int(VAL_RATIO * len(df))
    train_df = df.iloc[:n_train].reset_index(drop=True)
    val_df = df.iloc[n_train:n_train+n_val].reset_index(drop=True)
    test_df = df.iloc[n_train+n_val:].reset_index(drop=True)
    for frame, path in [(train_df, TRAIN_CSV), (val_df, VAL_CSV), (test_df, TEST_CSV)]:
        frame[["hindi_clean", "english_clean"]].to_csv(path, index=False, encoding="utf-8")
    print(f"Train={len(train_df)}, Validation={len(val_df)}, Test={len(test_df)}")

    print("\n4) Building vocabularies from TRAIN data only...")
    hi_vocab = Vocabulary(MAX_HI_VOCAB, MIN_FREQ)
    en_vocab = Vocabulary(MAX_EN_VOCAB, MIN_FREQ)
    hi_vocab.build(train_df["hindi_clean"].apply(tokenize))
    en_vocab.build(train_df["english_clean"].apply(tokenize))
    hi_vocab.save(HI_VOCAB_JSON); en_vocab.save(EN_VOCAB_JSON)
    print("Hindi vocabulary:", len(hi_vocab))
    print("English vocabulary:", len(en_vocab))

    print("\nExample:")
    print("Hindi  :", train_df.iloc[0]["hindi_clean"])
    print("English:", train_df.iloc[0]["english_clean"])
    print("\nDATA PREPARATION COMPLETE")


if __name__ == "__main__":
    main()
