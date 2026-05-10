import pandas as pd

from agentscore_official.scoring import apply_score_spec


def test_apply_score_spec_numeric_threshold() -> None:
    X = pd.DataFrame({"a": [0.1, 0.9, 1.2], "b": [1, 2, 3]})
    spec = {
        "rules": [
            {"rule": {"type": "numeric_threshold", "feature": "a", "op": ">=", "threshold": 0.8}},
            {"rule": {"type": "numeric_threshold", "feature": "b", "op": ">", "threshold": 1.5}},
        ]
    }
    out = apply_score_spec(X, spec)
    assert out.tolist() == [0.0, 2.0, 2.0]
