import numpy as np

from src.inference.scoring import scale_anomaly_score
from src.model.inference import AnomalyModel


def test_personal_scores_use_default_twenty_percent_and_missing_profile_falls_back():
    model = object.__new__(AnomalyModel)
    model.model_version = "test"
    model.threshold = 0.5
    model.predict_scores = lambda _segments: np.array([10.0, 20.0])

    blended = model.predict(np.zeros((2, 3)), personal_scores=np.array([1.0, 0.0]))
    assert np.allclose(blended["scores"], [0.2, 0.8])
    assert blended["personalize_weight_used"] == 0.2

    fallback = model.predict(np.zeros((2, 3)))
    assert np.allclose(fallback["scores"], [10.0, 20.0])
    assert fallback["personalize_weight_used"] == 0.0


def test_score_scaling_is_bounded_and_keeps_raw_score():
    mapped = scale_anomaly_score(1.0, scale=1.0)
    assert mapped["score"] == 73.11
    assert mapped["raw_score"] == 1.0
    assert mapped["severity"] == "High"
