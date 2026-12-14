import shutil
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from imblearn.over_sampling import RandomOverSampler
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.model_selection import (StratifiedKFold, cross_val_score,
                                     train_test_split)
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

from config import (CONFUSION_MATRIX_PATH, DATA_PATH,
                     MODEL_COMPARISON_PATH, MODEL_PATH)
from src.preprocess import preprocess_data

NUMERIC_FEATURES = [
    'has_profile_pic',
    'bio_length',
    'followers',
    'following',
    'account_age_days',
    'posts',
    'posts_per_day',
    'verified',
]
CATEGORICAL_FEATURES = ['platform']


def build_pipeline(classifier):
    preprocessor = ColumnTransformer(
        transformers=[
            ('numeric', StandardScaler(), NUMERIC_FEATURES),
            (
                'platform',
                OneHotEncoder(drop='first', handle_unknown='ignore'),
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder='drop',
    )

    return ImbPipeline(
        steps=[
            ('preprocessor', preprocessor),
            # Use RandomOverSampler instead of SMOTE to avoid k-NN errors on
            # very small class splits during cross-validation folds.
            ('oversample', RandomOverSampler(random_state=42)),
            ('classifier', classifier),
        ]
    )


def evaluate_model(pipeline, X_test, y_test):
    y_pred = pipeline.predict(X_test)
    return {
        'Accuracy': accuracy_score(y_test, y_pred),
        'Precision': precision_score(y_test, y_pred, zero_division=0),
        'Recall': recall_score(y_test, y_pred, zero_division=0),
        'F1 Score': f1_score(y_test, y_pred, zero_division=0),
        'Classification Report': classification_report(y_test, y_pred, zero_division=0),
    }


def main():
    root = Path(__file__).resolve().parent.parent
    static_dir = root / 'app' / 'static'

    print('Loading dataset from', DATA_PATH)
    df = pd.read_csv(DATA_PATH)
    X, y = preprocess_data(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=42,
    )

    models = {
        'Logistic Regression': LogisticRegression(max_iter=2000, random_state=42, class_weight='balanced'),
        'Decision Tree': RandomForestClassifier(n_estimators=200, random_state=42, class_weight='balanced'),
        'Random Forest': RandomForestClassifier(n_estimators=200, random_state=42, class_weight='balanced'),
        'SVM': SVC(probability=True, random_state=42, class_weight='balanced'),
    }

    results = {}
    best_pipeline = None
    best_f1 = -1.0
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    for name, estimator in models.items():
        pipeline = build_pipeline(estimator)
        print(f'\nEvaluating {name}')
        cv_scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring='f1', n_jobs=-1)
        print(f'Cross-validation F1 scores: {cv_scores}')
        print(f'Mean CV F1: {cv_scores.mean():.4f}')

        pipeline.fit(X_train, y_train)
        metrics = evaluate_model(pipeline, X_test, y_test)
        results[name] = {
            'CV F1': cv_scores.mean(),
            'Accuracy': metrics['Accuracy'],
            'Precision': metrics['Precision'],
            'Recall': metrics['Recall'],
            'F1 Score': metrics['F1 Score'],
        }

        print(metrics['Classification Report'])

        if metrics['F1 Score'] > best_f1:
            best_f1 = metrics['F1 Score']
            best_pipeline = pipeline

    if best_pipeline is None:
        raise RuntimeError('No model pipeline was selected.')

    Path(MODEL_PATH).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, MODEL_PATH)
    print(f'Best model pipeline saved to {MODEL_PATH}')

    cm = confusion_matrix(y_test, best_pipeline.predict(X_test))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Real', 'Fake'])
    disp.plot(cmap='Blues')
    confusion_path = Path(CONFUSION_MATRIX_PATH)
    confusion_path.parent.mkdir(parents=True, exist_ok=True)
    disp.figure_.savefig(confusion_path)
    plt.close(disp.figure_)
    print(f'Confusion matrix saved to {confusion_path}')

    results_df = pd.DataFrame(results).T
    ax = results_df[['CV F1', 'Accuracy', 'Precision', 'Recall', 'F1 Score']].plot(kind='bar', figsize=(10, 6))
    ax.set_title('Model Comparison')
    ax.set_ylabel('Score')
    ax.set_ylim(0, 1)
    plt.xticks(rotation=30)
    plt.tight_layout()

    graph_path = Path(MODEL_COMPARISON_PATH)
    graph_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(graph_path)
    plt.close()
    print(f'Model comparison chart saved to {graph_path}')

    static_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(graph_path, static_dir / graph_path.name)
    shutil.copy(Path(CONFUSION_MATRIX_PATH), static_dir / Path(CONFUSION_MATRIX_PATH).name)
    print(f'Model comparison chart copied to {static_dir}')
    print(f'Confusion matrix copied to {static_dir}')


if __name__ == '__main__':
    main()
