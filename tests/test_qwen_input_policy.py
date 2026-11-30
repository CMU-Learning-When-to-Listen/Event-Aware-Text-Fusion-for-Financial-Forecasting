"""CPU-only checks for Qwen framing and pooling; no model or data needed."""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from qwen_input_policy import MODEL_DEFAULT, RAW, frame_sequences, validate_tokenizer_policy
from encode_fed_qwen_chunks import last_token_pool


class Tokenizer:
    pad_token_id = 151643
    eos_token_id = 151645

    def __call__(self, text, *, add_special_tokens, truncation):
        assert not truncation
        return {'input_ids': [7, len(text)] + ([self.pad_token_id] if add_special_tokens else [])}


def test_validates_default_wrapper_and_distinguishes_eos():
    tok = Tokenizer()
    assert validate_tokenizer_policy(tok, MODEL_DEFAULT) == 151643
    assert tok.eos_token_id == 151645
    tok.eos_token_id = 151643
    with pytest.raises(ValueError, match='pad/eos'):
        validate_tokenizer_policy(tok, MODEL_DEFAULT)
    tok.eos_token_id = 151645
    class BrokenTokenizer(Tokenizer):
        def __call__(self, text, *, add_special_tokens, truncation):
            return {'input_ids': [7, 151645] if add_special_tokens else [7]}

    with pytest.raises(ValueError, match='wrapper'):
        validate_tokenizer_policy(BrokenTokenizer(), MODEL_DEFAULT)
    tok.pad_token_id = 151644
    with pytest.raises(ValueError, match='pad/eos'):
        validate_tokenizer_policy(tok, MODEL_DEFAULT)


def test_framing_copies_content_and_preserves_legacy():
    content = [[1, 2], [3]]
    assert frame_sequences(content, RAW, 3) == [[1, 2], [3]]
    assert frame_sequences(content, MODEL_DEFAULT, 3) == [[1, 2, 151643], [3, 151643]]
    assert content == [[1, 2], [3]]


def test_context_limit_includes_terminal():
    assert frame_sequences([[1, 2]], MODEL_DEFAULT, 3) == [[1, 2, 151643]]
    with pytest.raises(ValueError, match='context'):
        frame_sequences([[1, 2, 3]], MODEL_DEFAULT, 3)


def test_pooling_selects_real_marker_not_identical_left_pad():
    ids = torch.tensor([[151643, 8, 151643], [9, 10, 151643]])
    mask = torch.tensor([[0, 1, 1], [1, 1, 1]])
    hidden = torch.tensor([[[100.], [8.], [11.]], [[9.], [10.], [12.]]])
    assert ids[0, 0] == ids[0, 2] == 151643
    assert last_token_pool(hidden, mask).squeeze(-1).tolist() == [11., 12.]
