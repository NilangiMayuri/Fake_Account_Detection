import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / '.env')

SECRET_KEY = os.environ.get('SECRET_KEY', 'dev-secret-key')
SQLALCHEMY_DATABASE_URI = os.environ.get(
    'DATABASE_URL',
    f'sqlite:///{BASE_DIR / "app.db"}'
)
SQLALCHEMY_TRACK_MODIFICATIONS = False
MODEL_PATH = os.environ.get('MODEL_PATH', str(BASE_DIR / 'model' / 'model.pkl'))
MODEL_COMPARISON_PATH = os.environ.get(
    'MODEL_COMPARISON_PATH',
    str(BASE_DIR / 'model' / 'model_comparison.png')
)
CONFUSION_MATRIX_PATH = os.environ.get(
    'CONFUSION_MATRIX_PATH',
    str(BASE_DIR / 'model' / 'confusion_matrix.png')
)

DATA_PATH = os.environ.get('DATA_PATH', str(BASE_DIR / 'data' / 'fake_social_media.csv'))
