import streamlit as st
from nltk.sentiment import SentimentIntensityAnalyzer
from textblob import TextBlob
from sentence_transformers import SentenceTransformer
import chromadb
import pandas as pd
import os
import matplotlib.pyplot as plt
import plotly.express as px
from fpdf import FPDF
import base64

# Initialize components
@st.cache_resource
def load_components():
    model = SentenceTransformer("all-MiniLM-L6-v2")
    sia = SentimentIntensityAnalyzer()
    client = chromadb.Client()
    
    # Load or create collection
    try:
        collection = client.get_collection("sentiment_docs")
    except:
        collection = client.create_collection("sentiment_docs")
        # Load and add data
        data_path = "data/processed/cleaned_text.csv"
        if os.path.exists(data_path):
            df = pd.read_csv(data_path)
            texts = df['cleaned_text'].fillna("").tolist()
            originals = df['text'].fillna("").tolist()  # Original text for display
            ids = [str(i) for i in range(len(texts))]
            embeddings = model.encode(texts).tolist()
            metadatas = [{"original": orig} for orig in originals]
            collection.add(embeddings=embeddings, documents=texts, metadatas=metadatas, ids=ids)
    
    return model, sia, collection
    
    return model, sia, collection

model, sia, collection = load_components()

# Sentiment functions
def get_sentiment_vader(text):
    score = sia.polarity_scores(text)['compound']
    if score >= 0.01:  # Lowered threshold for more positive classifications
        return "Positive", score
    elif score <= -0.01:  # Lowered threshold for more negative classifications
        return "Negative", score
    else:
        return "Neutral", score

def get_sentiment_textblob(text):
    score = TextBlob(text).sentiment.polarity
    if score > 0:
        return "Positive", score
    elif score < 0:
        return "Negative", score
    else:
        return "Neutral", score

# Streamlit UI
st.title("Sentiment Analysis Dashboard")
st.markdown("Analyze sentiment of text and find similar opinions from collected data.")

# Sidebar for options
st.sidebar.header("Options")
model_choice = st.sidebar.selectbox("Choose Sentiment Model", ["VADER", "TextBlob"])
show_viz = st.sidebar.checkbox("Show Dataset Sentiment Distribution")
batch_mode = st.sidebar.checkbox("Batch Analysis Mode")

# Visualization
if show_viz:
    st.header("Dataset Sentiment Distribution")
    # Load cleaned data and compute sentiments
    data_path = "data/processed/cleaned_text.csv"
    if os.path.exists(data_path):
        df = pd.read_csv(data_path)
        sentiments = []
        for text in df['cleaned_text'].fillna(""):
            if model_choice == "VADER":
                sent, _ = get_sentiment_vader(text)
            else:
                sent, _ = get_sentiment_textblob(text)
            sentiments.append(sent)
        
        sent_counts = pd.Series(sentiments).value_counts()
        fig = px.pie(sent_counts, values=sent_counts.values, names=sent_counts.index, title="Sentiment Distribution")
        st.plotly_chart(fig)
    else:
        st.warning("Cleaned data not found.")

# Main analysis
if batch_mode:
    st.header("Batch Analysis")
    batch_input = st.text_area("Enter multiple statements (one per line):", height=200)
    if st.button("Analyze Batch"):
        if batch_input.strip():
            lines = [line.strip() for line in batch_input.split('\n') if line.strip()]
            results = []
            for line in lines:
                if model_choice == "VADER":
                    sentiment, score = get_sentiment_vader(line)
                else:
                    sentiment, score = get_sentiment_textblob(line)
                
                # Similar opinions
                query_emb = model.encode([line])
                res = collection.query(query_embeddings=query_emb.tolist(), n_results=1, include=["documents", "metadatas"])
                similar_doc = res.get("documents", [[]])[0][0] if res.get("documents") and res["documents"][0] else ""
                similar_metas = res.get("metadatas", [[]])[0]
                meta = similar_metas[0] if similar_metas and len(similar_metas) > 0 else {}
                original = meta.get("original", similar_doc) if isinstance(meta, dict) else similar_doc
                similar = original[:100] + "..." if len(original) > 100 else original if original else "No similar found"
                
                results.append({
                    "Text": line,
                    "Sentiment": sentiment,
                    "Score": score,
                    "Similar Opinion": similar
                })
                
                results.append({
                    "Text": line,
                    "Sentiment": sentiment,
                    "Score": score,
                    "Similar Opinion": similar
                })
            
            df_results = pd.DataFrame(results)
            st.dataframe(df_results)
            
            # Export options
            csv = df_results.to_csv(index=False)
            st.download_button("Download CSV", csv, "batch_sentiment.csv", "text/csv")
            
            # PDF export
            pdf = FPDF()
            pdf.add_page()
            pdf.set_font("Arial", size=12)
            pdf.cell(200, 10, txt="Batch Sentiment Analysis Report", ln=True, align='C')
            for _, row in df_results.iterrows():
                pdf.cell(200, 10, txt=f"Text: {row['Text'][:50]}...", ln=True)
                pdf.cell(200, 10, txt=f"Sentiment: {row['Sentiment']} (Score: {row['Score']:.2f})", ln=True)
                pdf.cell(200, 10, txt=f"Similar: {row['Similar Opinion'][:100]}...", ln=True)
                pdf.cell(200, 10, txt="", ln=True)
            
            pdf_output = pdf.output(dest='S').encode('latin1')
            st.download_button("Download PDF", pdf_output, "batch_report.pdf", "application/pdf")
        else:
            st.warning("Please enter some text.")
else:
    # Single analysis
    user_input = st.text_area("Enter your statement:", height=100)
    if st.button("Analyze Sentiment"):
        if user_input.strip():
            if model_choice == "VADER":
                sentiment, score = get_sentiment_vader(user_input)
            else:
                sentiment, score = get_sentiment_textblob(user_input)
            
            st.subheader("Sentiment Analysis Result")
            st.write(f"**Sentiment:** {sentiment}")
            st.write(f"**Score:** {score:.2f}")
            
            # Similar opinions
            try:
                query_emb = model.encode([user_input])
                results = collection.query(query_embeddings=query_emb.tolist(), n_results=3, include=["documents", "metadatas"])
                similar_docs = results.get("documents", [[]])[0]
                similar_metas = results.get("metadatas", [[]])[0]
                
                st.subheader("Top Similar Opinions from Dataset")
                if similar_docs:
                    for i, doc in enumerate(similar_docs):
                        meta = similar_metas[i] if i < len(similar_metas) and similar_metas[i] else {}
                        original = meta.get("original", doc) if isinstance(meta, dict) else doc
                        # Truncate for display
                        display_text = original[:200] + "..." if len(original) > 200 else original
                        st.write(f"{i+1}. {display_text}")
                else:
                    st.write("No similar opinions found.")
            except Exception as e:
                st.error(f"Error retrieving similar opinions: {e}")
                st.subheader("Top Similar Opinions from Dataset")
                st.write("Unable to load similar opinions due to an error.")
        else:
            st.warning("Please enter some text to analyze.")

st.markdown("---")
st.markdown("**Dataset Topics:** AI Tools, Electric Vehicles, Mental Health")
st.markdown("**Data Source:** DuckDuckGo search snippets")