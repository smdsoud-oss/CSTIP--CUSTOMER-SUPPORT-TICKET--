import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

from preprocess import (
    handle_missing_values,
    remove_duplicates,
    clean_text
)

df = pd.read_csv("data/final_dataset.csv")

df = handle_missing_values(df)

df = remove_duplicates(df)





df["ticket_text"] = (
    df["ticket_text"]
    .apply(clean_text)
)


print("Dataset Shape After Preprocessing:", df.shape)

print("\nCategory Distribution:")
print(df["category"].value_counts())


# Features and Labels
X = df["ticket_text"]
y = df["category"]

# TF-IDF
vectorizer = TfidfVectorizer(max_features=5000)

X_tfidf = vectorizer.fit_transform(X)

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X_tfidf,
    y,
    test_size=0.2,
    random_state=42
)

# Train Model
model = LogisticRegression(max_iter=1000)

model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nCategory Model Accuracy:")
print(f"{accuracy * 100:.2f}%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# -------------------------------
# Confusion Matrix
# -------------------------------
from sklearn.metrics import ConfusionMatrixDisplay
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(8,6))

ConfusionMatrixDisplay.from_predictions(
    y_test,
    y_pred,
    cmap="Blues",
    xticks_rotation=45,
    ax=ax
)

plt.title("Category Confusion Matrix")

plt.tight_layout()

plt.savefig(
    "category_confusion_matrix.png",
    dpi=300
)

plt.show()
# -------------------------------
# Save Model
# -------------------------------
joblib.dump(model, "models/category_model.pkl")
joblib.dump(
    vectorizer,
    "models/category_vectorizer.pkl"
)

print("\nCategory model saved successfully!")