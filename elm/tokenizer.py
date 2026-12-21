"""Byte-level BPE Tokenizer for ELM with native GGUF serialization and deserialization."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

SPECIAL_TOKENS = ["<pad>", "<bos>", "<eos>", "<unk>"]
PAD_TOKEN_ID = 0
BOS_TOKEN_ID = 1
EOS_TOKEN_ID = 2
UNK_TOKEN_ID = 3


class ELMTokenizer:
    """Self-contained Byte-Level BPE tokenizer that embeds cleanly inside GGUF files."""

    def __init__(self, tokenizer: Tokenizer) -> None:
        self._tok = tokenizer
        self.pad_token_id = self._tok.token_to_id("<pad>")
        self.bos_token_id = self._tok.token_to_id("<bos>")
        self.eos_token_id = self._tok.token_to_id("<eos>")
        self.unk_token_id = self._tok.token_to_id("<unk>")

        if self.pad_token_id is None:
            self.pad_token_id = PAD_TOKEN_ID
        if self.bos_token_id is None:
            self.bos_token_id = BOS_TOKEN_ID
        if self.eos_token_id is None:
            self.eos_token_id = EOS_TOKEN_ID
        if self.unk_token_id is None:
            self.unk_token_id = UNK_TOKEN_ID

    @property
    def vocab_size(self) -> int:
        return self._tok.get_vocab_size()

    @classmethod
    def train_from_texts(
        cls,
        texts: Iterable[str],
        vocab_size: int = 4096,
        min_frequency: int = 2,
    ) -> ELMTokenizer:
        """Train a fresh ByteLevel BPE tokenizer from an iterable of strings."""
        tok = Tokenizer(models.BPE(unk_token="<unk>"))
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder = decoders.ByteLevel()

        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=min_frequency,
            special_tokens=SPECIAL_TOKENS,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        )
        tok.train_from_iterator(texts, trainer=trainer)
        return cls(tok)

    @classmethod
    def train_from_files(
        cls,
        files: list[str | Path],
        vocab_size: int = 4096,
        min_frequency: int = 2,
    ) -> ELMTokenizer:
        """Train a fresh ByteLevel BPE tokenizer from text files."""
        tok = Tokenizer(models.BPE(unk_token="<unk>"))
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder = decoders.ByteLevel()

        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=min_frequency,
            special_tokens=SPECIAL_TOKENS,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        )
        tok.train([str(f) for f in files], trainer=trainer)
        return cls(tok)

    def encode(
        self,
        text: str,
        add_bos: bool = False,
        add_eos: bool = False,
    ) -> list[int]:
        ids = self._tok.encode(text).ids
        if add_bos:
            ids = [self.bos_token_id] + ids
        if add_eos:
            ids = ids + [self.eos_token_id]
        return ids

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return self._tok.decode(ids, skip_special_tokens=skip_special_tokens)

    def id_to_token(self, token_id: int) -> str:
        tok = self._tok.id_to_token(token_id)
        return tok if tok is not None else "<unk>"

    def save(self, path: str | Path) -> None:
        self._tok.save(str(path))

    @classmethod
    def load(cls, path: str | Path) -> ELMTokenizer:
        return cls(Tokenizer.from_file(str(path)))

    def to_gguf_metadata(self) -> dict[str, object]:
        """Export vocab, merges, token types, and special IDs in standard GGUF format."""
        raw = json.loads(self._tok.to_str())
        vocab_map: dict[str, int] = raw["model"]["vocab"]
        ordered_tokens = [""] * len(vocab_map)
        for token_str, idx in vocab_map.items():
            ordered_tokens[idx] = token_str

        special_set = set(SPECIAL_TOKENS)
        # GGUF token_type enum: 1 = NORMAL, 3 = CONTROL
        token_types = [3 if tok in special_set else 1 for tok in ordered_tokens]

        raw_merges = raw["model"].get("merges", [])
        merges: list[str] = []
        for entry in raw_merges:
            if isinstance(entry, (list, tuple)) and len(entry) == 2:
                merges.append(f"{entry[0]} {entry[1]}")
            elif isinstance(entry, str):
                merges.append(entry)

        return {
            "model": "gpt2",
            "pre": "default",
            "tokens": ordered_tokens,
            "token_types": token_types,
            "merges": merges,
            "bos_token_id": self.bos_token_id,
            "eos_token_id": self.eos_token_id,
            "unk_token_id": self.unk_token_id,
            "pad_token_id": self.pad_token_id,
        }

    @classmethod
    def from_gguf_metadata(
        cls,
        tokens: list[str],
        merges: list[str],
        bos_token_id: int = BOS_TOKEN_ID,
        eos_token_id: int = EOS_TOKEN_ID,
        unk_token_id: int = UNK_TOKEN_ID,
        pad_token_id: int = PAD_TOKEN_ID,
    ) -> ELMTokenizer:
        """Reconstruct a functional ByteLevel BPE tokenizer directly from GGUF metadata."""
        vocab = {tok: idx for idx, tok in enumerate(tokens)}
        merge_pairs: list[tuple[str, str]] = []
        for m in merges:
            parts = m.split(" ", 1)
            if len(parts) == 2:
                merge_pairs.append((parts[0], parts[1]))

        unk_str = tokens[unk_token_id] if 0 <= unk_token_id < len(tokens) else "<unk>"
        tok = Tokenizer(models.BPE(vocab=vocab, merges=merge_pairs, unk_token=unk_str))
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder = decoders.ByteLevel()

        # Re-register special tokens so skip_special_tokens works cleanly on decode
        specials = []
        for sid in (pad_token_id, bos_token_id, eos_token_id, unk_token_id):
            if 0 <= sid < len(tokens):
                specials.append(tokens[sid])
        if specials:
            tok.add_special_tokens(specials)

        instance = cls(tok)
        instance.pad_token_id = pad_token_id
        instance.bos_token_id = bos_token_id
        instance.eos_token_id = eos_token_id
        instance.unk_token_id = unk_token_id
        return instance
