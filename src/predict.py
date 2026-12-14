import os
import joblib
import pandas as pd

def load_pipeline(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Pipeline not found at {path}")
    return joblib.load(path)

def predict_account(pipeline, values):
    if isinstance(values, dict):
        data = pd.DataFrame([values])
    else:
        data = pd.DataFrame(values)

    prediction = pipeline.predict(data)
    probability = None
    if hasattr(pipeline, "predict_proba"):
        try:
            probability = pipeline.predict_proba(data)[0, 1]
        except Exception:
            probability = None

    return int(prediction[0]), probability

def explain_prediction(values, probability=None, prediction=None):
    if isinstance(values, dict):
        data = values
    else:
        data = values[0] if isinstance(values, list) and values else {}

    reasons = []
    if data.get('has_profile_pic') == 0:
        reasons.append('no profile picture')
    if data.get('verified') == 0:
        reasons.append('not verified')
    if data.get('bio_length', 0) <= 20:
        reasons.append('a very short bio')
    if data.get('followers', 0) < 100 and data.get('following', 0) > 200:
        reasons.append('an unusual followers/following pattern')
    if data.get('posts_per_day', 0) > 5:
        reasons.append('very high posting activity')
    if data.get('account_age_days', 0) < 30:
        reasons.append('a very new account')

    if prediction == 1:
        if reasons:
            explanation = 'The profile looks suspicious because it shows ' + ', '.join(reasons[:3]) + '.'
        else:
            explanation = 'The profile looks suspicious based on the feature pattern learned by the model.'
    else:
        if reasons:
            explanation = 'The profile looks more legitimate because it does not show ' + ', '.join(reasons[:3]) + '.'
        else:
            explanation = 'The profile looks consistent with a legitimate account based on the learned patterns.'

    if probability is not None:
        explanation += f' Confidence: {probability * 100:.1f}%.'

    return explanation
