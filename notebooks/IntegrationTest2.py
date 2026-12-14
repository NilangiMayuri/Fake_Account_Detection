from huggingface_hub import list_models

def test_rf_and_isolation_forest():
    sample_data = [[1, 150, 100, 1, 40, 0]]

    rf_result = rf_model.predict(sample_data) # type: ignore
    iso_result = list_models.predict(sample_data)

    assert rf_result is not None
    assert iso_result is not None

