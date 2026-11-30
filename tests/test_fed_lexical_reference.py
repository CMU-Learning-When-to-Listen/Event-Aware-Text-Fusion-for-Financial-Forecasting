import numpy as np
from scripts.run_fed_lexical_reference import lexical_matrices

def test_fold_text_vocabulary_does_not_learn_development_words():
    fit = [{'model_text': text, 'market_et': f'2020-01-0{i}'} for i, text in enumerate(['shared alpha', 'shared beta'], 1)]
    dev = [{'model_text': 'futureword futureword', 'market_et': '2021-01-01'}]
    train, future, vectorizer = lexical_matrices(fit, dev)
    assert set(vectorizer.vocabulary_) == {'shared'}
    assert 'futureword' not in vectorizer.vocabulary_
    assert train.shape == (2, 1) and future.shape == (1, 1)
    assert np.isfinite(train).all() and np.isfinite(future).all()
