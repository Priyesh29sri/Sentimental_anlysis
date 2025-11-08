import pandas as pd
import re, string, nltk, spacy, os
from nltk.corpus import stopwords

nltk.download('stopwords')
stop_words = set(stopwords.words('english'))
nlp = spacy.load("en_core_web_sm")

def clean_text(text):
    if pd.isna(text): return ""
    text = text.lower()
    text = re.sub(r"http\S+|www\S+|https\S+", "", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def preprocess_text(text):
    text = clean_text(text)
    doc = nlp(text)
    tokens = [token.lemma_ for token in doc if token.is_alpha and token.text not in stop_words]
    return " ".join(tokens)

if __name__ == "__main__":
    df = pd.read_csv("data/raw/web_duckduckgo.csv")
    df["text"] = df["title"].fillna("") + " " + df["snippet"].fillna("")
    df["cleaned_text"] = df["text"].apply(preprocess_text)
    # Ensure output directory exists
    out_dir = os.path.join("data", "processed")
    os.makedirs(out_dir, exist_ok=True)

    out_path = os.path.join(out_dir, "cleaned_text.csv")
    df.to_csv(out_path, index=False)
    print(f"✅ Preprocessing complete — saved to {out_path}")
