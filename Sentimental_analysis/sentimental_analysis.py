
# sentiment_analysis.py
from nltk.sentiment import SentimentIntensityAnalyzer
from sentence_transformers import SentenceTransformer
import chromadb
import pandas as pd
import os

# --------------------------- 
# Initialize components
# ---------------------------
model = SentenceTransformer("all-MiniLM-L6-v2")
sia = SentimentIntensityAnalyzer()

client = chromadb.Client()

# Check if collection exists, if not create and populate
try:
    collection = client.get_collection("sentiment_docs")
    print("✅ Collection 'sentiment_docs' loaded.")
except:
    print("📝 Collection 'sentiment_docs' not found. Creating and populating...")
    collection = client.create_collection("sentiment_docs")
    
    # Load cleaned data
    data_path = "data/processed/cleaned_text.csv"
    if os.path.exists(data_path):
        df = pd.read_csv(data_path)
        texts = df['cleaned_text'].fillna("").tolist()
        ids = [str(i) for i in range(len(texts))]
        
        # Generate embeddings
        embeddings = model.encode(texts).tolist()
        
        # Add to collection
        collection.add(
            embeddings=embeddings,
            documents=texts,
            ids=ids
        )
        print(f"✅ Added {len(texts)} documents to collection.")
    else:
        print("❌ Cleaned data file not found. Run preprocessing first.")# ---------------------------
# Helper Functions
# ---------------------------

def get_sentiment(text):
    """Analyze sentiment polarity using VADER."""
    score = sia.polarity_scores(text)['compound']
    if score >= 0.05:
        return "Positive 😊", score
    elif score <= -0.05:
        return "Negative 😞", score
    else:
        return "Neutral 😐", score

def get_similar_opinions(text, n=3):
    """Fetch top N semantically similar opinions from Chroma."""
    query_emb = model.encode([text])
    results = collection.query(query_embeddings=query_emb.tolist(), n_results=n)
    return results["documents"][0]

def analyze_text(text):
    """Complete analysis pipeline."""
    sentiment, score = get_sentiment(text)
    related = get_similar_opinions(text)

    print("\n🧠 Sentiment Analysis Result:")
    print(f"Sentiment: {sentiment} (score: {score:.2f})")

    print("\n🔍 Top Similar Opinions:")
    for i, doc in enumerate(related, 1):
        print(f"{i}. {doc}")

# ---------------------------
# Test
# ---------------------------
if __name__ == "__main__":
    sample = input("💬 Enter your statement: ")
    analyze_text(sample)
