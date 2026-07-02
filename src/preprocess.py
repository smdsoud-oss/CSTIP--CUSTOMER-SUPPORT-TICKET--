import pandas as pd
import re

STOP_WORDS = {
    "a", "an", "the", "is", "are",
    "was", "were", "to", "of",
    "and", "in", "on", "for",
    "with", "at", "by", "from",
    "that", "this", "it"
}

# =====================================
# HANDLE MISSING VALUES
# =====================================

def handle_missing_values(df):

    if "ticket_text" in df.columns:
        df["ticket_text"] = df["ticket_text"].fillna(
            "No Ticket Description"
        )

    if "category" in df.columns:
        df["category"] = df["category"].fillna(
            df["category"].mode()[0]
        )

    if "priority" in df.columns:
        df["priority"] = df["priority"].fillna(
            df["priority"].mode()[0]
        )

    if "source_channel" in df.columns:
        df["source_channel"] = df["source_channel"].fillna(
            df["source_channel"].mode()[0]
        )

    return df


# =====================================
# REMOVE DUPLICATES
# =====================================

def remove_duplicates(df):

    return df.drop_duplicates()


# =====================================
# CLEAN TEXT
# =====================================

def clean_text(text):

    text = str(text).lower()

    text = re.sub(
        r'[^a-zA-Z\s]',
        '',
        text
    )

    text = re.sub(
        r'\d+',
        '',
        text
    )

    text = " ".join(
        text.split()
    )

    words = text.split()

    words = [
        word
        for word in words
        if word not in STOP_WORDS
    ]

    return " ".join(words)