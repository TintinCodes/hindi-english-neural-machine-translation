# NLP Assignment 2 — Hindi to English Neural Machine Translation

## Task 1 — Dataset Preparation

The project uses the Hindi configuration of AI4Bharat Samanantar. The dataset stores English as `src` and the Indic language as `tgt`, so Hindi (`tgt`) is used as model input and English (`src`) as target. English is lowercased, unnecessary symbols are removed, Hindi is normalized, and both languages are tokenized. Separate vocabularies are constructed from training data. `<pad>`, `<unk>`, `<sos>` and `<eos>` special tokens are used. Tokens are mapped to integer IDs and mini-batches are padded to equal sequence lengths.

## Task 2 — Encoder–Decoder Model

The Encoder contains an Embedding layer followed by an LSTM. The Embedding converts Hindi token IDs to dense vectors, and the LSTM learns sequential/contextual information. Its final hidden and cell states carry the encoded sentence information to the Decoder.

The Decoder contains an English Embedding layer, LSTM and Dense/Linear output layer. It generates English one token at a time. The output layer produces logits over the English vocabulary. PyTorch CrossEntropyLoss accepts raw logits, so an explicit Softmax is not needed before the loss.

## Task 3 — Training

The model uses Teacher Forcing, Cross-Entropy Loss and Adam. Default settings are 10 epochs, batch size 64, learning rate 0.001, embedding dimension 256, hidden dimension 512 and teacher forcing ratio 0.50. After execution, insert the actual training/validation values from `results/training_history.csv` and the graph from `results/loss_curve.png`.

## Task 4 — Evaluation

Use `results/20_unseen_translations.csv` to show Hindi input, reference English and model prediction for at least 20 unseen sentences. Use `results/metrics.json` for the actual BLEU score and optional exact-match accuracy. Discuss real examples of unknown words, word-order mistakes, missing words and incorrect grammar from the generated predictions.

## Task 5 — Analysis and Conclusion

### Advantages over Statistical Machine Translation

Encoder–Decoder models learn translation end-to-end rather than relying on separately engineered phrase tables, alignment models and translation probabilities. They learn contextual representations automatically, require less manual feature engineering, and optimize the Encoder and Decoder together.

### Limitations

This implementation uses only a subset of Samanantar and a fixed word-level vocabulary, so rare/unseen words may become `<unk>`. A basic LSTM Encoder must compress the source sentence into its final hidden/cell states, creating a bottleneck for long sentences. Hindi and English also have different word orders and grammar, which are difficult to learn from limited data. Greedy decoding can choose locally likely words without producing the best full translation.

### Improvement — Attention Mechanism

Attention would let the Decoder focus on different Encoder positions while generating each English token instead of relying mainly on a fixed-size final representation. This can improve long-sentence handling, reduce missing information, improve source-target alignment and potentially improve BLEU. A Transformer is a further improvement because it uses attention throughout the architecture.
