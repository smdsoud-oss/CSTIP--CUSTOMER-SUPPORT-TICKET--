import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

from sklearn.feature_extraction.text import TfidfVectorizer

from preprocess import (
    handle_missing_values,
    clean_text
)

# Load Dataset
df = pd.read_csv("data/final_dataset.csv")

df = handle_missing_values(df)

df["ticket_text"] = (
    df["ticket_text"]
    .apply(clean_text)
)

print("Dataset Shape After Preprocessing:", df.shape)

print("\nPriority Distribution:")
print(df["priority"].value_counts())



# Features and Labels
X = df["ticket_text"]
y = df["priority"]

# Create TF-IDF Vectorizer
vectorizer = TfidfVectorizer(
    max_features=20000,
    ngram_range=(1,3),
    min_df=2
)



X_tfidf = vectorizer.fit_transform(X)




#tran-test split
X_train, X_test, y_train, y_test = train_test_split(
    X_tfidf,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Train Model
from sklearn.ensemble import RandomForestClassifier

model = RandomForestClassifier(
    n_estimators=500,
    max_depth=30,
    min_samples_split=5,
    min_samples_leaf=2,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nPriority Model Accuracy:")
print(f"{accuracy * 100:.2f}%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))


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

plt.title("Priority Confusion Matrix")

plt.tight_layout()

plt.savefig(
    "priority_confusion_matrix.png",
    dpi=300
)

plt.show()

# Save Model
joblib.dump(model, "models/priority_model.pkl")

joblib.dump(
    vectorizer,
    "models/priority_vectorizer.pkl"
)

print("\nPriority model saved successfully!")