import pandas as pd


def preprocess_data(df):
        
        df = df.copy()

        # Drop rows missing the target
        df = df.dropna(subset=['is_fake'])

        # Ensure platform remains a string (categorical)
        df['platform'] = df['platform'].astype(str)

        # Split features and target
        X = df.drop('is_fake', axis=1)
        y = df['is_fake'].astype(int)

        return X, y