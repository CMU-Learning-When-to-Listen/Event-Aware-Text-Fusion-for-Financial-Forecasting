import numpy as np
import pytest

from scripts.run_qwen_train_framing import compare


def pair():
    raw = {'event_ids':np.array(['a','b']), 'doc_offsets':np.array([0,1,2]),
           'chunk_token_counts':np.array([3,4]), 'doc_token_counts':np.array([3,4]),
           'first2048_token_counts':np.array([3,4]),
           'chunk_embeddings':np.eye(2), 'first2048_embeddings':np.eye(2)}
    raw['chunk_model_input_token_counts'] = raw['chunk_token_counts'].copy()
    raw['first2048_model_input_token_counts'] = raw['first2048_token_counts'].copy()
    fixed = {k:v.copy() for k,v in raw.items()}
    fixed['chunk_model_input_token_counts'] += 1
    fixed['first2048_model_input_token_counts'] += 1
    return raw, fixed


def test_identity_and_marker_accounting():
    report = compare(*pair())
    assert report['documents'] == 2 and not report['forecast_outcomes_opened']
    assert report['chunk_embeddings']['cosine_mean'] == 1


def test_mismatched_events_rejected():
    raw, fixed = pair()
    fixed['event_ids'] = fixed['event_ids'][::-1]
    with pytest.raises(ValueError, match='Unmatched content'):
        compare(raw, fixed)


def test_missing_marker_rejected():
    raw, fixed = pair()
    fixed['chunk_model_input_token_counts'] -= 1
    with pytest.raises(ValueError, match='marker'):
        compare(raw, fixed)


@pytest.mark.parametrize('value', [np.nan, 3.])
def test_nonfinite_or_unnormalized_vectors_rejected(value):
    raw, fixed = pair()
    fixed['chunk_embeddings'][0,0] = value
    with pytest.raises(ValueError):
        compare(raw, fixed)
