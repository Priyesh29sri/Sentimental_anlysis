"""
Twitter Web Scraper using Selenium
Author: Priyesh
Description:
    Scrapes tweets from mobile Twitter search pages for sentiment analysis topics.
    Uses Selenium with Chrome WebDriver. Note: This may violate Twitter's Terms of Service.
    Use for educational purposes only and check your institution's policies.
"""

from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from webdriver_manager.chrome import ChromeDriverManager
from selenium.webdriver.common.by import By
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
import time
import urllib.parse
import pandas as pd
import os
from datetime import datetime

class TwitterSeleniumScraper:
    def __init__(self, topics, max_scrolls_per_topic=5):
        self.topics = topics
        self.max_scrolls = max_scrolls_per_topic
        self.driver = None

    def setup_driver(self):
        """Setup Chrome WebDriver with headless options"""
        options = Options()
        options.add_argument("--headless=new")
        options.add_argument("--disable-gpu")
        options.add_argument("--no-sandbox")
        options.add_argument("--disable-dev-shm-usage")
        options.add_argument("user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36")
        options.add_argument("--window-size=1920,1080")

        self.driver = webdriver.Chrome(service=Service(ChromeDriverManager().install()), options=options)

    def scrape_topic(self, query):
        """Scrape tweets for one topic"""
        print(f"\n🔍 Scraping tweets for: {query}")
        tweets = []

        # URL encode the query
        q = urllib.parse.quote(query)
        url = f"https://mobile.twitter.com/search?q={q}&src=typed_query&lang=en"

        self.driver.get(url)
        time.sleep(3)  # Wait for page to load

        for scroll in range(self.max_scrolls):
            print(f"  Scroll {scroll + 1}/{self.max_scrolls}")

            # Wait for tweets to load
            try:
                WebDriverWait(self.driver, 10).until(
                    EC.presence_of_element_located((By.XPATH, "//article"))
                )
            except:
                print("  No tweets found or page didn't load properly")
                break

            # Extract tweets
            articles = self.driver.find_elements(By.XPATH, "//article")
            for article in articles:
                try:
                    # Get tweet text
                    text_elements = article.find_elements(By.XPATH, ".//div[@data-testid='tweetText']")
                    text = text_elements[0].text if text_elements else ""

                    # Get username
                    username_elements = article.find_elements(By.XPATH, ".//div[@role='link']//span")
                    username = username_elements[0].text if username_elements else ""

                    # Get date (approximate)
                    date_elements = article.find_elements(By.XPATH, ".//time")
                    date = date_elements[0].get_attribute('datetime') if date_elements else ""

                    if text and username:
                        tweets.append({
                            'platform': 'x',
                            'topic': query,
                            'username': username,
                            'date': date,
                            'text': text
                        })
                except Exception as e:
                    continue

            # Scroll down
            self.driver.execute_script("window.scrollTo(0, document.body.scrollHeight);")
            time.sleep(2)

        # Remove duplicates
        unique_tweets = []
        seen_texts = set()
        for tweet in tweets:
            if tweet['text'] not in seen_texts:
                unique_tweets.append(tweet)
                seen_texts.add(tweet['text'])

        print(f"  Collected {len(unique_tweets)} unique tweets")
        return pd.DataFrame(unique_tweets)

    def scrape_all(self):
        """Scrape and merge all topics"""
        self.setup_driver()
        all_data = []

        try:
            for topic in self.topics:
                df = self.scrape_topic(topic)
                all_data.append(df)
        finally:
            if self.driver:
                self.driver.quit()

        if all_data:
            combined = pd.concat(all_data, ignore_index=True)
            print(f"\nTotal collected: {len(combined)}")

            # Save output
            os.makedirs("data/raw", exist_ok=True)
            filename = f"data/raw/x_scraped_tweets_{datetime.now().strftime('%Y%m%d_%H%M')}.csv"
            combined.to_csv(filename, index=False)
            print(f"\n💾 Saved dataset → {filename}")

            return combined
        else:
            print("\nNo data collected.")
            return pd.DataFrame()


if __name__ == "__main__":
    topics = [
        "AI tools OR artificial intelligence tools",
        "electric vehicles OR EV cars",
        "mental health OR self care",
        "movies OR films OR cinema",
        "technology OR tech innovations"
    ]

    scraper = TwitterSeleniumScraper(topics, max_scrolls_per_topic=3)
    df = scraper.scrape_all()

    if not df.empty:
        print("\n📊 Sample Data:")
        print(df[['topic', 'username', 'text']].head(10).to_string(index=False))
        print(f"\n✅ Total tweets collected: {df.shape[0]}")
    else:
        print("No tweets collected.")