from src import preprocess


def test_preprocessing_to_random_forest():
    sample_data = [[1, 150, 100, 1, 40, 0]]
    processed_data = preprocess(sample_data)
    prediction = rf_model.predict(processed_data) # type: ignore

    assert prediction is not None


