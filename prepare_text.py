"""Download public text and build a recorded BPE dataset."""

import argparse
import hashlib
import importlib.metadata
import json
import urllib.request
from pathlib import Path

import numpy as np


TEXT_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"


def prepare(directory, text_file=None, vocabulary=8192):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    source = Path(text_file) if text_file else directory / "tinyshakespeare.txt"
    if not source.exists():
        if text_file:
            raise FileNotFoundError(source)
        temporary = source.with_suffix(".download")
        with urllib.request.urlopen(TEXT_URL, timeout=60) as response:
            temporary.write_bytes(response.read())
        temporary.replace(source)
    text = source.read_text(encoding="utf-8")
    if len(text) < 10000:
        raise ValueError("Expected at least 10,000 characters of training text.")
    split = int(len(text) * 0.9)
    train_text, valid_text = text[:split], text[split:]
    tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=vocabulary, min_frequency=2,
                                  special_tokens=["<pad>", "<unk>", "<bos>", "<eos>"],
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False)
    tokenizer.train_from_iterator([train_text], trainer=trainer)
    tokenizer.save(str(directory / "tokenizer.json"))
    train = np.asarray(tokenizer.encode(train_text).ids, dtype=np.int64)
    valid = np.asarray(tokenizer.encode(valid_text).ids, dtype=np.int64)
    np.savez_compressed(directory / "tokens.npz", train=train, valid=valid)
    metadata = {"source": str(source) if text_file else TEXT_URL,
                "text_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                "tokenizer_sha256": hashlib.sha256((directory / "tokenizer.json").read_bytes()).hexdigest(),
                "tokenizers_version": importlib.metadata.version("tokenizers"),
                "vocab_size": tokenizer.get_vocab_size(), "train_tokens": len(train), "valid_tokens": len(valid),
                "split": "first 90% of characters for training; tokenizer trained only on that split",
                "task": "next-token language modeling", "pretrained_weights": False}
    (directory / "manifest.json").write_text(json.dumps(metadata, indent=2))
    return metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("data/lm_text"))
    parser.add_argument("--text-file", type=Path)
    args = parser.parse_args()
    print(json.dumps(prepare(args.out, args.text_file), indent=2))
