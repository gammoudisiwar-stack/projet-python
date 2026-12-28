"""
Week 2: Preprocessing & Feature Engineering
"""

import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

FEATURE_COLS = ['Age', 'Gender', 'Education', 'Country', 'Ethnicity',
                'Nscore', 'Escore', 'Oscore', 'Ascore', 'Cscore',
                'Impulsive', 'SS', 'Personality_Risk', 'Age_Education']

def load_data():
    """Charger les données"""
    column_names = [
        'ID', 'Age', 'Gender', 'Education', 'Country', 'Ethnicity',
        'Nscore', 'Escore', 'Oscore', 'Ascore', 'Cscore', 'Impulsive', 'SS',
        'Alcohol', 'Amphet', 'Amyl', 'Benzos', 'Caff', 'Cannabis', 'Choc',
        'Coke', 'Crack', 'Ecstasy', 'Heroin', 'Ketamine', 'Legalh',
        'LSD', 'Meth', 'Mushrooms', 'Nicotine', 'Semer', 'VSA'
    ]
    df = pd.read_csv('drug_consumption.csv', names=column_names)
    print(f"Dataset chargé: {df.shape}")
    print(f"Colonnes: {df.columns.tolist()[:10]}...")
    return df

def encode_target(df):
    """Encoder la variable cible Cannabis"""
    # CL0-CL1: Non-user (0), CL2-CL6: User (1)
    target_map = {'CL0': 0, 'CL1': 0, 'CL2': 1, 'CL3': 1, 'CL4': 1, 'CL5': 1, 'CL6': 1}
    df['Cannabis_Binary'] = df['Cannabis'].map(target_map)
    print(f"\nDistribution cible:\n{df['Cannabis_Binary'].value_counts(normalize=True)}")
    return df

def feature_engineering(df):
    """Créer de nouvelles features"""
    # Personality risk score
    df['Personality_Risk'] = (df['Nscore'] + df['Impulsive'] + df['SS']) / 3
    
    # Age-Education interaction
    df['Age_Education'] = df['Age'] * df['Education']
    
    print(f"\nNouvelles features créées: Personality_Risk, Age_Education")
    return df

def preprocess_and_split(df):
    """Preprocessing et split des données"""
    X = df[FEATURE_COLS]
    y = df['Cannabis_Binary']

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # La mise à l'échelle et SMOTE sont dans le pipeline du modèle (modeling.py) :
    # ils sont ainsi ajustés sur les seules données d'entraînement de chaque pli.
    os.makedirs('data', exist_ok=True)
    np.save('data/X_train.npy', X_train.to_numpy())
    np.save('data/X_test.npy', X_test.to_numpy())
    np.save('data/y_train.npy', y_train.to_numpy())
    np.save('data/y_test.npy', y_test.to_numpy())
    joblib.dump(FEATURE_COLS, 'data/feature_names.pkl')
    print(f"\nTrain: {X_train.shape} - Test: {X_test.shape}")

    return X_train.to_numpy(), X_test.to_numpy(), y_train.to_numpy(), y_test.to_numpy()

def visualize_preprocessing(X_train, y_train):
    """Visualiser les résultats du preprocessing"""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].bar(['Non-User', 'User'], np.bincount(y_train))
    axes[0].set_title('Distribution des classes (entraînement)')
    axes[0].set_ylabel('Count')

    corr = pd.DataFrame(X_train, columns=FEATURE_COLS).corr()
    sns.heatmap(corr, ax=axes[1], cmap='coolwarm', center=0)
    axes[1].set_title('Corrélation des Features')

    plt.tight_layout()
    plt.savefig('data/preprocessing_results.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("\nVisualisations sauvegardées: data/preprocessing_results.png")

def main():
    print("=== SEMAINE 2: PREPROCESSING & FEATURE ENGINEERING ===\n")
    df = feature_engineering(encode_target(load_data()))
    X_train, X_test, y_train, y_test = preprocess_and_split(df)
    visualize_preprocessing(X_train, y_train)
    print("\n✓ Preprocessing terminé!")

if __name__ == "__main__":
    main()
