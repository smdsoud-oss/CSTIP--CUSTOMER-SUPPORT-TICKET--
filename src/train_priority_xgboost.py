import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report

from xgboost import XGBClassifier

from preprocess import (
    handle_missing_values,
    clean_text
)


# Load Dataset
df = pd.read_csv("data/final_dataset_cleaned.csv")

df = handle_missing_values(df)



df["ticket_text"] = (
    df["ticket_text"]
    .apply(clean_text)
)

X = df["ticket_text"]
y = df["priority"]

# Encode labels
encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)

# TF-IDF
vectorizer = TfidfVectorizer(
    max_features=20000,
    ngram_range=(1,3),
    min_df=2
)

X_tfidf = vectorizer.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_tfidf,
    y_encoded,
    test_size=0.2,
    random_state=42,
    stratify=y_encoded
)

model = XGBClassifier(
    objective="multi:softprob",
    num_class=3,

    n_estimators=500,
    learning_rate=0.05,

    max_depth=8,
    min_child_weight=3,

    subsample=0.8,
    colsample_bytree=0.8,

    gamma=0.2,

    reg_alpha=0.1,
    reg_lambda=1,

    random_state=42,

    eval_metric="mlogloss",

    n_jobs=-1
)

model.fit(X_train, y_train)

pred = model.predict(X_test)

accuracy = accuracy_score(y_test, pred)

print("\nPriority Accuracy:")
print(f"{accuracy*100:.2f}%")

print("\nClassification Report:")
print(classification_report(y_test, pred))

joblib.dump(
    model,
    "models/priority_xgboost.pkl"
)
joblib.dump(
    vectorizer,
    "models/tfidf_vectorizer.pkl"
)
joblib.dump(
    encoder,
    "models/priority_encoder.pkl"
)

print("\nXGBoost Priority Model Saved")