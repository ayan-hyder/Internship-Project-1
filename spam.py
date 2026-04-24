import pandas as pd
import string
import pickle
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

nltk.download('stopwords', quiet=True)

# ── Load Data ──────────────────────────────────────────────────────────────────
print("\n📂 Loading dataset...")
data = pd.read_csv('spam.csv', encoding='latin-1')
data = data[['v1', 'v2']]
data.columns = ['label', 'message']
data['label'] = data['label'].map({'ham': 0, 'spam': 1})
print(f"   ✔ {len(data)} messages loaded | Spam: {data['label'].sum()} | Ham: {(data['label']==0).sum()}")

# ── Preprocessing ──────────────────────────────────────────────────────────────
ps = PorterStemmer()
stop_words = set(stopwords.words('english'))

def preprocess(text):
    text = text.lower()
    text = ''.join([c for c in text if c not in string.punctuation])
    words = text.split()
    words = [ps.stem(word) for word in words if word not in stop_words]
    return ' '.join(words)

print("🔧 Preprocessing messages...")
data['message'] = data['message'].apply(preprocess)
print("   ✔ Done")

# ── Train/Test Split ───────────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    data['message'], data['label'], test_size=0.2, random_state=42
)

# ── TF-IDF Vectorization ───────────────────────────────────────────────────────
print("📊 Vectorizing with TF-IDF...")
vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)
print("   ✔ Done")

# ── Train Model ────────────────────────────────────────────────────────────────
print("🤖 Training Naive Bayes classifier...")
model = MultinomialNB(alpha=0.1)
model.fit(X_train_vec, y_train)
print("   ✔ Model trained")

# ── Evaluate ───────────────────────────────────────────────────────────────────
y_pred = model.predict(X_test_vec)

print("\n" + "="*50)
print("           MODEL RESULTS")
print("="*50)
print(f"  Accuracy : {accuracy_score(y_test, y_pred)*100:.2f}%")
print("\n  Classification Report:")
print(classification_report(y_test, y_pred, target_names=['Ham', 'Spam']))

# ── Save Model ─────────────────────────────────────────────────────────────────
pickle.dump(model, open('model.pkl', 'wb'))
pickle.dump(vectorizer, open('vectorizer.pkl', 'wb'))
print("  💾 model.pkl and vectorizer.pkl saved")

# ── Load Model (to prove saving works) ────────────────────────────────────────
model = pickle.load(open('model.pkl', 'rb'))
vectorizer = pickle.load(open('vectorizer.pkl', 'rb'))

# ── Sample Tests ───────────────────────────────────────────────────────────────
print("\n" + "="*50)
print("       SAMPLE MESSAGES - AUTO TEST")
print("="*50)
samples = [
    "URGENT! You have won a cash prize. Call now!",
    "WINNER!! Claim your free gift voucher today",
    "Congratulations! You have been selected for a $1000 reward",
    "Hey, are we meeting today?",
    "Call me when you reach home",
    "I'll be late for class today"
]

for msg in samples:
    processed = preprocess(msg)
    msg_vec = vectorizer.transform([processed])
    pred = model.predict(msg_vec)[0]
    prob = model.predict_proba(msg_vec)[0][1] * 100
    label = "Spam ❌" if pred == 1 else "Not Spam ✅"
    print(f"  {label} ({prob:.1f}% spam) | \"{msg[:45]}...\"" if len(msg) > 45 else f"  {label} ({prob:.1f}% spam) | \"{msg}\"")

# ── Helper: show confusion matrix ─────────────────────────────────────────────
def show_confusion_matrix():
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Ham', 'Spam'], yticklabels=['Ham', 'Spam'])
    plt.title('Confusion Matrix - Model Evaluation')
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.tight_layout()
    plt.savefig('confusion_matrix.png', dpi=150)
    print("\n  📈 Confusion matrix saved as confusion_matrix.png")
    plt.show()

# ── Interactive Input Loop ─────────────────────────────────────────────────────
print("\n" + "="*50)
print("       LIVE CLASSIFIER - TYPE YOUR EMAIL")
print("="*50)
print("  You can now test the model yourself!")
print("  Type any message and press Enter to check if it is spam.")
print("  ─────────────────────────────────────────────────────")
print("  SPECIAL COMMANDS:")
print("    'cm'  or  'confusion matrix'  or  'show confusion matrix'")
print("                          → Opens the Confusion Matrix chart")
print("    'exit'                → Quits the program")
print("  ─────────────────────────────────────────────────────\n")

# keywords that trigger confusion matrix
CM_TRIGGERS = {'cm', 'confusion matrix', 'show confusion matrix'}

while True:
    user_msg = input("Enter message: ")

    if user_msg.lower() == 'exit':
        print("\n👋 Exiting. Goodbye!")
        break

    if user_msg.strip().lower() in CM_TRIGGERS:
        print("  📊 Opening confusion matrix...")
        show_confusion_matrix()
        print()
        continue

    if user_msg.strip() == "":
        print("  ⚠  Please enter a message.\n")
        continue

    processed = preprocess(user_msg)
    msg_vec = vectorizer.transform([processed])
    prediction = model.predict(msg_vec)[0]
    probability = model.predict_proba(msg_vec)[0][1] * 100

    is_spam = probability >= 30

    print(f"  Result     : {'Spam ❌' if is_spam else 'Not Spam ✅'}")
    print(f"  Confidence : {probability:.1f}% spam probability\n")