from agentscore_official import make_synthetic_stroke_dataset


def test_synthetic_stroke_dataset_shape_and_columns() -> None:
    data = make_synthetic_stroke_dataset(n_samples=200, random_state=7)
    assert data["X"].shape == (200, 18)
    assert data["X_train"].shape[1] == 18
    assert data["X_test"].shape[1] == 18
    assert set(data["X"].columns) == set(data["feature_names"])
    assert data["target_name"] == "stroke_outcome"
    assert data["y"].isin([0, 1]).all()
    assert 0.05 <= float(data["y"].mean()) <= 0.50
