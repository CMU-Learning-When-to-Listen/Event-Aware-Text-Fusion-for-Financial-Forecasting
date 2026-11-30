"""Validated input framing for the fixed Qwen3 embedding tokenizer."""

RAW = 'raw-content-v1'
MODEL_DEFAULT = 'model-default-v2'
TERMINAL_ID = 151643
POLICIES = (RAW, MODEL_DEFAULT)


def validate_tokenizer_policy(tokenizer, policy):
    """Verify the local tokenizer's default single-sequence postprocessor."""
    if policy not in POLICIES:
        raise ValueError('Unknown input policy: ' + policy)
    if policy == RAW:
        return None
    if tokenizer.pad_token_id != TERMINAL_ID or tokenizer.eos_token_id == TERMINAL_ID:
        raise ValueError('Unexpected Qwen pad/eos token IDs')
    for text in ('A short example.', 'Another example: 25 basis points.'):
        raw = tokenizer(text, add_special_tokens=False, truncation=False)['input_ids']
        wrapped = tokenizer(text, add_special_tokens=True, truncation=False)['input_ids']
        if not raw or wrapped != raw + [TERMINAL_ID]:
            raise ValueError('Tokenizer default wrapper is not content followed by 151643')
    return TERMINAL_ID


def frame_sequences(sequences, policy, context_length):
    """Copy content IDs and optionally append the verified terminal token."""
    if policy not in POLICIES:
        raise ValueError('Unknown input policy: ' + policy)
    if context_length <= 0:
        raise ValueError('Context length must be positive')
    output = []
    for sequence in sequences:
        if not sequence:
            raise ValueError('Empty content sequence')
        framed = list(sequence)
        if policy == MODEL_DEFAULT:
            framed.append(TERMINAL_ID)
        if len(framed) > context_length:
            raise ValueError('Framed input exceeds model context length')
        output.append(framed)
    return output
