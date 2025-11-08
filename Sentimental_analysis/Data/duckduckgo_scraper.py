"""
DuckDuckGo Web Scraper for Sentiment Analysis Data
Author: Priyesh
Description:
    Scrapes search result snippets from DuckDuckGo for various topics.
    Extracts text content that can be used for sentiment analysis.
"""

import requests
from bs4 import BeautifulSoup
import pandas as pd
import time
import urllib.parse
import os
from datetime import datetime

class DuckDuckGoScraper:
    def __init__(self, topics, max_results_per_topic=50):
        self.topics = topics
        self.max_results = max_results_per_topic
        self.headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
        }

    def search_topic(self, query):
        """Search DuckDuckGo for a topic and extract result snippets"""
        print(f"\n🔍 Searching DuckDuckGo for: {query}")
        texts = []

        # URL encode query
        q = urllib.parse.quote(query)
        url = f"https://duckduckgo.com/html/?q={q}"

        try:
            response = requests.get(url, headers=self.headers)
            response.raise_for_status()

            soup = BeautifulSoup(response.text, 'html.parser')

            # Find result snippets
            results = soup.find_all('div', class_='result__snippet')
            for result in results[:self.max_results]:
                text = result.get_text(strip=True)
                if text and len(text) > 20:  # Filter short snippets
                    texts.append({
                        'platform': 'duckduckgo',
                        'topic': query,
                        'text': text,
                        'source': 'search_result'
                    })

            # Also get titles
            titles = soup.find_all('h2', class_='result__title')
            for title in titles[:self.max_results]:
                text = title.get_text(strip=True)
                if text and len(text) > 10:
                    texts.append({
                        'platform': 'duckduckgo',
                        'topic': query,
                        'text': text,
                        'source': 'title'
                    })

        except Exception as e:
            print(f"Error searching for {query}: {e}")

        print(f"  Collected {len(texts)} text snippets")
        return pd.DataFrame(texts)

    def scrape_all(self):
        """Scrape and merge all topics"""
        all_data = []

        for topic in self.topics:
            df = self.search_topic(topic)
            all_data.append(df)
            time.sleep(1)  # Be respectful to the server

        if all_data:
            combined = pd.concat(all_data, ignore_index=True)
            print(f"\nTotal collected: {len(combined)}")

            # Remove duplicates
            combined.drop_duplicates(subset=['text'], inplace=True)
            combined.reset_index(drop=True, inplace=True)

            print(f"After deduplication: {len(combined)}")

            # Save output
            os.makedirs("data/raw", exist_ok=True)
            filename = f"data/raw/duckduckgo_data_{datetime.now().strftime('%Y%m%d_%H%M')}.csv"
            combined.to_csv(filename, index=False)
            print(f"\n💾 Saved dataset → {filename}")

            return combined
        else:
            print("\nNo data collected.")
            return pd.DataFrame()


if __name__ == "__main__":
    topics = [
        "AI tools artificial intelligence",
        "electric vehicles EV cars",
        "mental health self care",
        "movies films cinema",
        "technology tech innovations"
    ]

    scraper = DuckDuckGoScraper(topics, max_results_per_topic=30)
    df = scraper.scrape_all()

    if not df.empty:
        print("\n📊 Sample Data:")
        print(df[['topic', 'source', 'text']].head(10).to_string(index=False))
        print(f"\n✅ Total text snippets collected: {df.shape[0]}")
    else:
        print("No data collected.")