from pathlib import Path

import pytest

from mistral.config import ModelConfig
from mistral.tokenizer import Tokenizer

MODEL_PATH = Path(__file__).parent.parent / "checkpoints" / "tokenizer.model"


@pytest.fixture(scope="module")
def tok():
    return Tokenizer(str(MODEL_PATH))


def test_bos_comes_first(tok):
    assert tok.encode("Hi I am Amit")[0] == 1


def test_known_ids(tok):
    assert tok.encode("Hello world") == [1, 22557, 1526]


@pytest.mark.parametrize("text", ["Hi I am Amit", "  two  spaces  ", "नमस्ते 🦜\nnew line", ""])
def test_round_trip(tok, text):
    assert tok.decode(tok.encode(text)) == text


def test_vocab_size_matches_config(tok):
    assert tok.model_processor.get_piece_size() == ModelConfig().vocab_size
