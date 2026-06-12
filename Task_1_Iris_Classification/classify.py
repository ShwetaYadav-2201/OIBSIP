import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

def generate_iris_csv(csv_file):
    """Generates the Iris.csv dataset from sklearn if it doesn't exist locally."""
    print(f"\n[INFO] '{csv_file}' not found. Generating it from scikit-learn dataset...")
    try:
        iris = load_iris()
        df = pd.DataFrame(data=iris.data, columns=['SepalLengthCm', 'SepalWidthCm', 'PetalLengthCm', 'PetalWidthCm'])
        # Map target numbers to species names (e.g. setosa, versicolor, virginica)
        species_map = {0: 'Iris-setosa', 1: 'Iris-versicolor', 2: 'Iris-virginica'}
        df['Species'] = [species_map[i] for i in iris.target]
        # Insert Id column to match the standard Kaggle dataset format
        df.insert(0, 'Id', range(1, len(df) + 1))
        df.to_csv(csv_file, index=False)
        print(f"[SUCCESS] Generated and saved as '{csv_file}'")
    except Exception as e:
        print(f"[ERROR] Failed to generate dataset: {e}")
        raise e

def main():
    print("==================================================")
    print("      Task 1: Iris Flower Classification         ")
    print("==================================================")
    
    csv_file = 'Iris.csv'
    
    # 1. Load/Generate Dataset
    if not os.path.exists(csv_file):
        generate_iris_csv(csv_file)
            
    print(f"\n[STEP 1] Loading dataset from '{csv_file}'...")
    df = pd.read_csv(csv_file)
    print("Dataset loaded successfully!")
    print(f"Dataset Shape: {df.shape[0]} rows, {df.shape[1]} columns")
    
    # Display basic info
    print("\n--- First 5 rows of the dataset ---")
    print(df.head())
    
    # Drop 'Id' column if it exists
    if 'Id' in df.columns:
        df = df.drop('Id', axis=1)
        
    # Extract features and target labels
    target_col = 'Species'
    X = df.drop(target_col, axis=1)
    y = df[target_col]
    
    # 2. Train-Test Split
    print("\n[STEP 2] Splitting data into Train (80%) and Test (20%) sets...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    print(f"Training set size: {len(X_train)} samples")
    print(f"Testing set size: {len(X_test)} samples")
    
    # 3. Model Training
    print("\n[STEP 3] Initializing and training Random Forest Classifier...")  
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    print("Model training completed!")
    
    # 4. Model Evaluation
    print("\n[STEP 4] Evaluating the model...")
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\nAccuracy Score: {accuracy * 100:.2f}%")
    
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    # 5. Save Confusion Matrix visualization
    print("\n[STEP 5] Generating and saving Confusion Matrix plot...")
    plt.figure(figsize=(8, 6))
    cm = confusion_matrix(y_test, y_pred)
    species_labels = np.unique(y)
    
    sns.heatmap(cm, annot=True, fmt='d', cmap='Oranges', 
                xticklabels=species_labels, yticklabels=species_labels)
    plt.title('Iris Flower Classification - Confusion Matrix', fontsize=14, fontweight='bold', pad=15)
    plt.xlabel('Predicted Species', fontsize=12)
    plt.ylabel('True Species', fontsize=12)
    plt.tight_layout()
    
    plot_path = 'confusion_matrix.png'
    plt.savefig(plot_path, dpi=300)
    print(f"[SUCCESS] Saved plot as '{plot_path}'")
    
    # 6. Prediction on new customized sample
    print("\n[STEP 6] Making a prediction on a new sample...")
    # Using a DataFrame with feature names to avoid warnings
    custom_input = pd.DataFrame([[5.1, 3.5, 1.4, 0.2]], columns=X.columns)
    print(f"Custom Input Features: {custom_input.values[0]}")
    
    prediction = model.predict(custom_input)
    print(f"Predicted Species Class: {prediction[0].upper()}")
    print("==================================================")

if __name__ == '__main__':
    main()
