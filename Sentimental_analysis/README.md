# Sentiment Analysis Dashboard

A comprehensive sentiment analysis project for college coursework, analyzing public opinions on AI Tools, Electric Vehicles, and Mental Health using web-scraped data.

## Features

- **Data Collection**: Scrapes search results from DuckDuckGo for relevant topics.
- **Text Preprocessing**: Cleans and lemmatizes text data using NLTK and SpaCy.
- **Sentiment Analysis**: Supports VADER and TextBlob models for accurate sentiment classification.
- **Semantic Search**: Finds similar opinions using Sentence Transformers and ChromaDB.
- **Interactive Dashboard**: Streamlit-based UI with visualizations, batch analysis, and export options.
- **Visualizations**: Pie charts showing sentiment distribution across the dataset.
- **Batch Processing**: Analyze multiple texts at once with CSV/PDF exports.

## Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/yourusername/sentimental_analysis.git
   cd sentimental_analysis
   ```

2. Create a virtual environment:
   ```bash
   python -m venv .venv
   .venv\Scripts\activate  # On Windows
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

4. Download NLTK and SpaCy models:
   ```python
   import nltk
   nltk.download('stopwords')
   nltk.download('vader_lexicon')

   import spacy
   spacy.cli.download("en_core_web_sm")
   ```

## Usage

### Data Collection
Run the DuckDuckGo scraper to collect data:
```bash
python Data/duckduckgo.py
```

### Preprocessing
Clean the collected data:
```bash
python Preprocessing/pp.py
```

### Sentiment Analysis (Command Line)
Analyze sentiments:
```bash
python Sentiment_Analysis/sentiment.py
```

### Interactive Dashboard
Launch the Streamlit app:
```bash
streamlit run app.py
```
- Choose sentiment model (VADER/TextBlob).
- Enable visualizations or batch mode.
- Enter text for analysis or upload batches.

## Project Structure

```
sentimental_analysis/
├── Data/
│   ├── data_x.py          # Twitter API scraper (alternative)
│   ├── duckduckgo.py      # DuckDuckGo data collection
│   ├── twitter_scraper.py # Selenium Twitter scraper
│   └── processed/         # Cleaned data
├── Preprocessing/
│   └── pp.py              # Text preprocessing
├── Sentiment_Analysis/
│   └── sentiment.py       # Sentiment analysis script
├── app.py                 # Streamlit dashboard
├── requirements.txt       # Dependencies
├── README.md              # This file
└── .gitignore             # Ignore venv, env files, etc.
```

## Data Sources

- **DuckDuckGo Search**: Scraped snippets for AI Tools, Electric Vehicles, Mental Health.
- **Topics Covered**: Technology innovation, EV adoption, mental health awareness.
- **Size**: ~150 cleaned text samples.

## Technologies Used

- **Python Libraries**: Pandas, NLTK, SpaCy, Streamlit, ChromaDB, Sentence Transformers.
- **APIs/Models**: DuckDuckGo Search, VADER, TextBlob, Sentence Transformers.
- **UI**: Streamlit for interactive dashboard.

## Results

- Accurate sentiment classification with model selection.
- Semantic similarity for opinion clustering.
- Visual insights into topic sentiments.

## Contributing

1. Fork the repository.
2. Create a feature branch.
3. Commit changes.
4. Push to the branch.
5. Open a Pull Request.

## License

This project is for educational purposes. Check data usage policies.

## Author

Priyesh - College Sentiment Analysis Project
