from zerfew.llm import validate_class_distribution
from zerfew.utils import extract_json_object


def test_validate_ok():
    obj = {"label_id": 2, "probs": [0.05, 0.05, 0.7, 0.05, 0.05, 0.05, 0.05]}
    probs, label, reason = validate_class_distribution(obj, 7)
    assert reason == "ok"
    assert probs is not None
    assert abs(probs.sum() - 1) < 1e-8
    assert label == 2


def test_reject_wrong_length():
    obj = {"label_id": 0, "probs": [0.5, 0.5]}
    probs, _, reason = validate_class_distribution(obj, 7)
    assert probs is None
    assert reason == "wrong_length"


def test_reject_missing_probs():
    obj = {"label_id": 3}
    probs, _, reason = validate_class_distribution(obj, 7)
    assert probs is None
    assert reason == "missing_probs"


def test_reject_negative_and_nan():
    probs, _, reason = validate_class_distribution({"probs": [0.2, -0.1, 0.9, 0, 0, 0, 0]}, 7)
    assert probs is None
    assert reason == "negative"
    probs, _, reason = validate_class_distribution({"probs": [0.2, float("nan"), 0.8, 0, 0, 0, 0]}, 7)
    assert probs is None


def test_extract_rejects_garbage():
    assert extract_json_object("not json") is None
    assert extract_json_object('{"label_id": 1, "probs": [0.2, 0.8]}')["label_id"] == 1
    assert extract_json_object("```json\n{\"a\": 1}\n```") == {"a": 1}
