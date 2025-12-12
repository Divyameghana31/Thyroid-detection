import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
import numpy as np

def load_and_preprocess_data(file_path):
    # Load dataset from CSV
    df = pd.read_csv(file_path)
    
    # Separate columns by datatype
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    categorical_cols = df.select_dtypes(exclude=[np.number]).columns
    
    # Impute numeric columns with mean
    num_imputer = SimpleImputer(strategy='mean')
    df[numeric_cols] = num_imputer.fit_transform(df[numeric_cols])
    
    # Impute categorical columns with most frequent
    cat_imputer = SimpleImputer(strategy='most_frequent')
    df[categorical_cols] = cat_imputer.fit_transform(df[categorical_cols])
    
    # Encode categorical columns using LabelEncoder
    for col in categorical_cols:
        df[col] = LabelEncoder().fit_transform(df[col])
    
    # Separate features and target variable (ensure 'target' is your label column)
    X = df.drop('target', axis=1)
    y = df['target']
    
    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Split into train and test sets (80/20)
    return train_test_split(X_scaled, y, test_size=0.2, random_state=42)

if __name__ == "__main__":
    # For quick test, replace 'your_dataset.csv' with your actual dataset filename
    X_train, X_test, y_train, y_test = load_and_preprocess_data('your_dataset.csv')
    print(f"Train shape: {X_train.shape}, Test shape: {X_test.shape}")
