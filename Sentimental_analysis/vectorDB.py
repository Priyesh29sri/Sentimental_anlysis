# create_vector_db.py
import chromadb
import pandas as pd
import numpy as np
import os

# Load embeddings and data
df = pd.read_csv("data/embeddings/duckduckgo_texts.csv")
embeddings = np.load("data/embeddings/duckduckgo_embeddings.npy")

# Initialize Chroma client
client = chromadb.Client()

# Create (or get existing) collection
collection_name = "sentiment_docs"
if collection_name in [c.name for c in client.list_collections()]:
    client.delete_collection(name=collection_name)

collection = client.create_collection(name=collection_name)

# Add data to collection
collection.add(
    embeddings=embeddings.tolist(),
    documents=df["cleaned_text"].astype(str).tolist(),
    metadatas=[{"topic": str(topic) if "topic" in df.columns else "general"} for topic in range(len(df))],
    ids=[str(i) for i in range(len(df))]
)

print(f"✅ Added {len(df)} documents to Chroma collection '{collection_name}'.")
