import pandas as pd
import numpy as np
import re
import pickle
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import os

# Initialize Flask app
app = Flask(__name__)
CORS(app)

# Global variables for model and vectorizer
model = None
vectorizer = None
model_accuracy = 0

# Step 1: Load and prepare the data
def load_data(file_path):
    """Load SMS spam dataset"""
    # FIX: Check if file exists before loading
    if not os.path.exists(file_path):
        raise FileNotFoundError(
            f"Dataset '{file_path}' not found!\n"
            "Download from: https://archive.ics.uci.edu/ml/datasets/SMS+Spam+Collection\n"
            "Place 'SMSSpamCollection' file in the same directory as this script."
        )

    messages = []
    labels = []

    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split('\t', 1)
            if len(parts) == 2:
                label, message = parts
                labels.append(label)
                messages.append(message)

    df = pd.DataFrame({'label': labels, 'message': messages})
    print(f"Loaded {len(df)} messages from dataset.")
    return df

# Step 2: Text preprocessing
def preprocess_text(text):
    """Clean and preprocess text"""
    text = text.lower()
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = ' '.join(text.split())
    return text

# Step 3: Exploratory Data Analysis
def perform_eda(df):
    """Perform exploratory data analysis"""
    # FIX: Ensure static directory exists here too
    os.makedirs('static', exist_ok=True)

    print("=" * 50)
    print("EXPLORATORY DATA ANALYSIS")
    print("=" * 50)

    print(f"\nDataset shape: {df.shape}")

    print("\nClass Distribution:")
    print(df['label'].value_counts())
    print("\nPercentage Distribution:")
    print(df['label'].value_counts(normalize=True) * 100)

    df['message_length'] = df['message'].apply(len)
    print("\nMessage Length Statistics:")
    print(df.groupby('label')['message_length'].describe())

    # FIX: Use fig, axes approach to avoid subplot/boxplot conflict
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    df['label'].value_counts().plot(kind='bar', color=['green', 'red'], ax=ax1)
    ax1.set_title('Spam vs Ham Distribution')
    ax1.set_xlabel('Label')
    ax1.set_ylabel('Count')
    ax1.tick_params(axis='x', rotation=0)

    # FIX: Pass ax= to boxplot so it doesn't create a new figure
    df.boxplot(column='message_length', by='label', ax=ax2)
    ax2.set_title('Message Length by Label')
    ax2.set_xlabel('Label')
    ax2.set_ylabel('Message Length')
    plt.suptitle('')

    plt.tight_layout()
    plt.savefig('static/eda_plots.png')
    plt.close()  # FIX: Close figure to free memory
    print("\nEDA plots saved as 'static/eda_plots.png'")

# Step 4: Build and train models
def train_models(X_train, X_test, y_train, y_test):
    """Train multiple models and compare performance"""
    models = {
        'Naive Bayes': MultinomialNB(),
        'Logistic Regression': LogisticRegression(max_iter=1000),
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42)
    }

    results = {}

    print("\n" + "=" * 50)
    print("MODEL TRAINING AND EVALUATION")
    print("=" * 50)

    for name, clf in models.items():
        print(f"\n{name}:")
        print("-" * 50)

        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)

        accuracy = accuracy_score(y_test, y_pred)
        results[name] = {
            'model': clf,
            'accuracy': accuracy,
            'y_pred': y_pred
        }

        print(f"Accuracy: {accuracy:.4f}")
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred))

        cm = confusion_matrix(y_test, y_pred)
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
        ax.set_title(f'{name} - Confusion Matrix')
        ax.set_ylabel('Actual')
        ax.set_xlabel('Predicted')
        save_path = f'static/{name.replace(" ", "_")}_confusion_matrix.png'
        plt.savefig(save_path)
        plt.close()  # FIX: Close figure after each save
        print(f"Confusion matrix saved as '{save_path}'")

    return results

# Step 5: Predict new messages
def predict_message(mdl, vect, message):
    """Predict if a message is spam or ham"""
    processed_message = preprocess_text(message)
    message_vectorized = vect.transform([processed_message])
    prediction = mdl.predict(message_vectorized)[0]
    probability = mdl.predict_proba(message_vectorized)[0]
    return prediction, probability

# Train and save model
def train_and_save_model():
    """Train model and save it"""
    global model, vectorizer, model_accuracy

    print("Loading data...")
    # FIX: Try both common dataset filenames
    for fname in ['SMSSpamCollection.txt', 'SMSSpamCollection']:
        if os.path.exists(fname):
            df = load_data(fname)
            break
    else:
        raise FileNotFoundError(
            "Dataset not found! Please download 'SMSSpamCollection' from:\n"
            "https://archive.ics.uci.edu/ml/datasets/SMS+Spam+Collection"
        )

    perform_eda(df)

    print("\nPreprocessing messages...")
    df['processed_message'] = df['message'].apply(preprocess_text)

    X = df['processed_message']
    y = df['label']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print("Vectorizing text...")
    vectorizer = TfidfVectorizer(max_features=3000, ngram_range=(1, 2))
    X_train_vectorized = vectorizer.fit_transform(X_train)
    X_test_vectorized = vectorizer.transform(X_test)

    results = train_models(X_train_vectorized, X_test_vectorized, y_train, y_test)

    model = results['Naive Bayes']['model']
    model_accuracy = results['Naive Bayes']['accuracy']

    print("\nSaving model and vectorizer...")
    with open('spam_model.pkl', 'wb') as f:
        pickle.dump(model, f)
    with open('vectorizer.pkl', 'wb') as f:
        pickle.dump(vectorizer, f)
    print("Model and vectorizer saved successfully!")

    print("\n" + "=" * 50)
    print("TESTING WITH SAMPLE MESSAGES")
    print("=" * 50)

    test_messages = [
        "Congratulations! You've won a free iPhone. Click here to claim now!",
        "Hey, are we still meeting for dinner tonight?",
        "URGENT! Your account has been compromised. Call 123-456-7890 immediately!",
        "Can you pick up some milk on your way home?",
        "Win £1000 cash! Text WIN to 12345 now!"
    ]

    for msg in test_messages:
        prediction, probability = predict_message(model, vectorizer, msg)
        print(f"\nMessage: {msg[:60]}...")
        print(f"Prediction: {prediction}")
        print(f"Probability (ham/spam): {probability[0]:.4f} / {probability[1]:.4f}")

    print("\n" + "=" * 50)
    print("MODEL TRAINING COMPLETE!")
    print("=" * 50)

    return model_accuracy

# Load existing model
def load_model():
    """Load pre-trained model"""
    global model, vectorizer, model_accuracy

    try:
        with open('spam_model.pkl', 'rb') as f:
            model = pickle.load(f)
        with open('vectorizer.pkl', 'rb') as f:
            vectorizer = pickle.load(f)
        model_accuracy = 0.97
        print("Model loaded successfully!")
        return True
    except FileNotFoundError:
        print("Model not found. Training new model...")
        model_accuracy = train_and_save_model()
        return True
    except Exception as e:
        print(f"Error loading model: {e}")
        return False

# Flask Routes
@app.route('/')
def index():
    """Serve the frontend HTML"""
    # FIX: Serve index.html from current directory (not static/)
    # Move index.html to static/ folder OR use this fix:
    if os.path.exists('static/index.html'):
        return send_from_directory('static', 'index.html')
    elif os.path.exists('index.html'):
        return send_from_directory('.', 'index.html')
    else:
        return "index.html not found. Place it in the same folder or in static/", 404

@app.route('/predict', methods=['POST'])
def predict():
    """Predict if a message is spam or ham"""
    try:
        data = request.json
        message = data.get('message', '')

        if not message:
            return jsonify({'error': 'No message provided'}), 400

        prediction, probability = predict_message(model, vectorizer, message)

        response = {
            'isSpam': prediction == 'spam',
            'prediction': prediction,
            'spamProb': float(probability[1]),
            'hamProb': float(probability[0]),
            'confidence': float(max(probability))
        }

        return jsonify(response)

    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/stats', methods=['GET'])
def get_stats():
    """Get model statistics"""
    try:
        stats = {
            'accuracy': float(model_accuracy),
            'model_type': 'Multinomial Naive Bayes',
            'features': 3000,
            'status': 'active'
        }
        return jsonify(stats)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None,
        'vectorizer_loaded': vectorizer is not None
    })

# Main execution
if __name__ == "__main__":
    os.makedirs('static', exist_ok=True)  # FIX: exist_ok=True to avoid error if folder exists

    load_model()

    print("\n" + "=" * 50)
    print("STARTING FLASK SERVER")
    print("=" * 50)
    print("\nServer running at: http://localhost:5000")
    print("API endpoint: http://localhost:5000/predict")
    print("\nPress CTRL+C to stop the server")
    print("=" * 50 + "\n")

    app.run(debug=True, host='0.0.0.0', port=5000)
