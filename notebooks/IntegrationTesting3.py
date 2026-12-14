def test_prediction_database_integration():
    prediction = "Fake Account"

    status = save_prediction(prediction) # type: ignore

    assert status == True


    