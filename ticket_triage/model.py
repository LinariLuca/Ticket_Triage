"""The learning model: word and letter patterns (TF-IDF) + logistic regression. Letter patterns survive typos."""

from typing import List, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, make_pipeline

CONFIDENCE_THRESHOLD = 0.6  # below this the ticket goes to a human instead of being routed automatically


def build_model():
    features = FeatureUnion([("words", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
                             ("letters", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True))])
    return make_pipeline(features, LogisticRegression(C=10, max_iter=2000))


def predict_with_confidence(model, texts: List[str]) -> Tuple[np.ndarray, np.ndarray]:
    probabilities = model.predict_proba(texts)
    return model.classes_[probabilities.argmax(axis=1)], probabilities.max(axis=1)
