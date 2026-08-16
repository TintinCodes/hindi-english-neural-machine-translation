# Hindi-English Neural Machine Translation

Hindi → English Neural Machine Translation using a Seq2Seq Encoder–Decoder LSTM and AI4Bharat Samanantar.

## Files you run

Run only these, in order:

```bash
python 01_prepare_data.py
python 02_train.py
python 03_evaluate.py
```

The other Python files (`config.py`, `data_utils.py`, `model.py`) are imported automatically.

## 1. Install dependencies

```bash
pip install -r requirements.txt
```

## 2. Prepare data

```bash
python 01_prepare_data.py
```

This streams a manageable Samanantar subset, cleans Hindi/English, tokenizes, creates the train/validation/test split, creates vocabularies, converts the project to saved data files, and prepares padding support.

Generated files:

```text
data/train.csv
data/validation.csv
data/test.csv
artifacts/hindi_vocab.json
artifacts/english_vocab.json
```

**Dataset direction:** Samanantar stores English as `src` and Hindi as `tgt`; this project therefore uses `tgt` as Hindi input and `src` as English target.

## 3. Train model

```bash
python 02_train.py
```

The model uses an Encoder embedding + LSTM, decoder embedding + LSTM + dense output layer, Teacher Forcing, Cross-Entropy Loss, and Adam.

Generated files:

```text
artifacts/best_hindi_english_seq2seq.pt
results/training_history.csv
results/loss_curve.png
```

## 4. Evaluate

```bash
python 03_evaluate.py
```

This produces at least 20 unseen translations, BLEU score, optional exact-match accuracy, and error-analysis hints.

Generated files:

```text
results/20_unseen_translations.csv
results/bleu_evaluation_predictions.csv
results/metrics.json
```

## Main settings

Edit `config.py` only if needed. Defaults: 20,000 raw samples, max 20 tokens per sentence, embedding 256, hidden dimension 512, 10 epochs, batch size 64, learning rate 0.001, teacher forcing 0.50.

## Assignment requirements covered

Task 1: cleaning, tokenization, vocabulary, integer sequences and padding.  
Task 2: Encoder and Decoder with Embedding, LSTM, hidden/cell states and dense output.  
Task 3: Teacher Forcing, Cross-Entropy, Adam, epochs/batch/LR and loss curves.  
Task 4: 20 unseen sentences, BLEU, sample outputs and error analysis.  
Task 5: theoretical analysis is provided separately in `ASSIGNMENT_WRITEUP.md`.
