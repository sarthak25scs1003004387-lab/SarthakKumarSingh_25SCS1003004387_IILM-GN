# Sentiment Analysis using Logistic Regression
# Basic Program

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# --------------------------
# 1. Sample Dataset (You can replace with real dataset)
# --------------------------
data = {
    'review': [
        "This product is amazing, I loved it!",
        "Worst experience ever, very disappointed.",
        "Absolutely fantastic service.",
        "I hate this item, waste of money.",
        "The quality is great and delivery was fast.",
        "Terrible packaging and useless support."
    ],
    'sentiment': [1, 0, 1, 0, 1, 0]  # 1 = Positive, 0 = Negative
}

df = pd.DataFrame(data)

# --------------------------
# 2. Train-Test Split
# --------------------------
X_train, X_test, y_train, y_test = train_test_split(
    df['review'], df['sentiment'], test_size=0.3, random_state=42
)

# --------------------------
# 3. Text Vectorization (TF-IDF)
# --------------------------
vectorizer = TfidfVectorizer()
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# --------------------------
# 4. Train Logistic Regression Model
# --------------------------
model = LogisticRegression()
model.fit(X_train_tfidf, y_train)

# --------------------------
# 5. Evaluation
# --------------------------
y_pred = model.predict(X_test_tfidf)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# --------------------------
# 6. Testing on New Reviews
# --------------------------
new_reviews = [
    "I really enjoy using this product",
    "This is the worst purchase I have made"
]

new_reviews_tfidf = vectorizer.transform(new_reviews)
predictions = model.predict(new_reviews_tfidf)

for review, label in zip(new_reviews, predictions):
    print(f"Review: {review} --> Sentiment: {'Positive' if label==1 else 'Negative'}")