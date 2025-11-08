# embed_texts.py
from sentence_transformers import SentenceTransformer
import pandas as pd
import numpy as np
import os

# Load your cleaned dataset
df = pd.read_csv("data/processed/cleaned_text.csv")

# Check which column has your cleaned text
print("Columns:", df.columns)
# Use 'cleaned_text' if that’s what you named it
texts = df["cleaned_text"].astype(str).tolist()

# Load sentence embedding model
print("🔹 Loading embedding model...")
model = SentenceTransformer("all-MiniLM-L6-v2")

# Generate embeddings
print("🔹 Generating embeddings for all texts...")
embeddings = model.encode(texts, show_progress_bar=True, batch_size=32)

# Save embeddings to .npy file
os.makedirs("data/embeddings", exist_ok=True)
np.save("data/embeddings/duckduckgo_embeddings.npy", embeddings)

# Save the corresponding text + topics
df.to_csv("data/embeddings/duckduckgo_texts.csv", index=False)

print(f"✅ Done! Generated {len(embeddings)} embeddings.")
print("💾 Saved to data/embeddings/duckduckgo_embeddings.npy")
