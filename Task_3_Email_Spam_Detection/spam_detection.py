import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

def generate_spam_csv(csv_file):
    """Generates a realistic mock SMS/Email Spam dataset to ensure the code runs offline."""
    print(f"\n[INFO] '{csv_file}' not found. Generating sample Spam/Ham dataset...")
    
    # 50 ham (legitimate) messages
    ham_messages = [
        "Hey, are we still meeting for lunch today?",
        "Can you send me the report by this evening?",
        "Please let me know if you need any help with the code.",
        "Got it, thanks for letting me know.",
        "Sorry, I will be a bit late for the meeting.",
        "Happy birthday! Hope you have a great day ahead.",
        "Can we schedule a call for tomorrow morning?",
        "No problem, let's connect later.",
        "Did you watch the match last night? It was amazing.",
        "Don't forget to buy milk on your way home.",
        "Thanks for the dinner yesterday, it was delicious.",
        "I'm on my way, will reach in 10 minutes.",
        "Could you please review my pull request?",
        "Great work on the presentation, the team loved it.",
        "Let me check and get back to you by noon."
    ] * 4 # 60 ham samples
    
    # 50 spam messages
    spam_messages = [
        "Congratulations! You've won a free $1000 Walmart gift card. Click here to claim your prize!",
        "URGENT: Your account has been suspended. Please log in here to verify your identity.",
        "Get rich quick! Learn how to make $5000 a week working from home.",
        "FREE entry into our weekly prize draw! Text WIN to 80082 to claim your ticket.",
        "Dear customer, you have won a cash prize of £500,000. Contact us immediately to claim.",
        "Get the best deals on watches and luxury items. Shop now and save 80%!",
        "Guaranteed loan approval with no credit check. Click link to apply online now.",
        "You are selected for a free trial. Hurry, offer valid for a limited time only!",
        "Double your money in just 24 hours. Invest now in our secure fund.",
        "Enlarge your income today! Try our new work from home business plan.",
        "Claim your free trial voucher today. Limited slots remaining!",
        "Unsecured personal loans up to $50,000. Low rates, apply inside."
    ] * 5 # 60 spam samples
    
    data = []
    for msg in ham_messages:
        data.append({'v1': 'ham', 'v2': msg})
    for msg in spam_messages:
        data.append({'v1': 'spam', 'v2': msg})
        
    df = pd.DataFrame(data)
    # Shuffle dataset
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    df.to_csv(csv_file, index=False)
    print(f"[SUCCESS] Generated and saved as '{csv_file}'")

def main():
    print("==================================================")
    print("      Task 3: Email/SMS Spam Detection ML        ")
    print("==================================================")
    
    csv_file = 'spam.csv'
    
    # 1. Load/Generate Dataset
    if not os.path.exists(csv_file):
        generate_spam_csv(csv_file)
        
    print(f"\n[STEP 1] Loading dataset from '{csv_file}'...")
    df = pd.read_csv(csv_file)
    print("Dataset loaded successfully!")
    print(f"Dataset Shape: {df.shape[0]} rows, {df.shape[1]} columns")
    
    # Display basic info
    print("\n--- First 5 rows of the dataset ---")
    print(df.head())
    
    # 2. Text preprocessing and Vectorization
    print("\n[STEP 2] Vectorizing text data using TF-IDF...")
    X = df['v2'] # Text column
    y = df['v1'] # Label column (ham/spam)
    
    vectorizer = TfidfVectorizer(stop_words='english', lowercase=True)
    X_vectorized = vectorizer.fit_transform(X)
    print("Text vectorization completed!")
    
    # 3. Train-Test Split
    print("\n[STEP 3] Splitting data into Train (80%) and Test (20%) sets...")
    X_train, X_test, y_train, y_test = train_test_split(X_vectorized, y, test_size=0.2, random_state=42, stratify=y)
    print(f"Training set size: {X_train.shape[0]} samples")
    print(f"Testing set size: {X_test.shape[0]} samples")
    
    # 4. Model Training
    print("\n[STEP 4] Training Multinomial Naive Bayes model...")
    model = MultinomialNB()
    model.fit(X_train, y_train)
    print("Model training completed!")
    
    # 5. Model Evaluation
    print("\n[STEP 5] Evaluating the model...")
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\nAccuracy Score: {accuracy * 100:.2f}%")
    
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    # Save Confusion Matrix plot
    print("\n[STEP 6] Generating and saving Confusion Matrix plot...")
    plt.figure(figsize=(6, 5))
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Oranges', xticklabels=['Ham', 'Spam'], yticklabels=['Ham', 'Spam'])
    plt.title('Email Spam Detection - Confusion Matrix', fontsize=14, fontweight='bold', pad=15)
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.tight_layout()
    
    plot_path = 'spam_confusion_matrix.png'
    plt.savefig(plot_path, dpi=300)
    print(f"[SUCCESS] Saved plot as '{plot_path}'")
    
    # 6. Test on custom user inputs
    print("\n[STEP 7] Testing on new email/SMS inputs...")
    test_inputs = [
        "Hey! Are we still playing football tonight at 7?",
        "Urgent: You won $5000 voucher. Reply WIN to claim prize instantly!"
    ]
    
    # Vectorize inputs
    test_vectorized = vectorizer.transform(test_inputs)
    predictions = model.predict(test_vectorized)
    
    for text, pred in zip(test_inputs, predictions):
        print(f"\nInput: \"{text}\"")
        print(f"Prediction: {pred.upper()}")
    print("==================================================")

if __name__ == '__main__':
    main()
