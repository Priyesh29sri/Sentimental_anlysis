"""
Social Media Sentiment Analysis - Twitter Data Collector
Author: Priyesh (Updated by Gemini for API v2)
Description:
    Collects high-quality English tweets related to various topics for sentiment analysis
    using the Twitter API v2 (Tweepy Client).
"""

import pandas as pd
from tqdm import tqdm
import os
from datetime import datetime
from dotenv import load_dotenv
import tweepy
import urllib.parse

class TwitterDataCollector:
    def __init__(self, topics, max_tweets_per_topic=100, lang='en', client=None):
        self.topics = topics
        self.max_tweets = max_tweets_per_topic
        self.lang = lang
        self.client = client

    def collect_topic(self, query):
        """Scrape tweets for one topic using Twitter API v2"""
        print(f"\n🔍 Collecting tweets for: {query}")
        tweets_list = []
        
        # v2 query string. We filter retweets and specify the language.
        query_str = f"({query}) -is:retweet lang:{self.lang}"
        
        try:
            # Use search_recent_tweets for API v2
            # We ask for user fields and tweet fields to get the data we need
            response = self.client.search_recent_tweets(
                query=query_str,
                max_results=self.max_tweets,
                tweet_fields=["created_at", "public_metrics", "author_id"],
                user_fields=["username", "verified", "public_metrics"],
                expansions=["author_id"]
            )
            
            # API v2 returns tweets and user data separately
            tweets = response.data
            includes = response.includes
            users = includes.get('users', []) if includes else []
            
            # Create a dictionary to easily look up user info by their ID
            user_lookup = {user.id: user for user in users}

            if tweets:
                for tweet in tweets:
                    user = user_lookup.get(tweet.author_id)
                    if user:
                        tweets_list.append({
                            'platform': 'x',
                            'topic': query,
                            'tweet_id': tweet.id,
                            'date': tweet.created_at,
                            'username': user.username,
                            'verified': user.verified,
                            'followers': user.public_metrics.get('followers_count', 0),
                            'text': tweet.text,
                            'like_count': tweet.public_metrics.get('like_count', 0),
                            'retweet_count': tweet.public_metrics.get('retweet_count', 0),
                            'reply_count': tweet.public_metrics.get('reply_count', 0),
                            'url': f"https://twitter.com/{user.username}/status/{tweet.id}"
                        })
        
        except Exception as e:
            print(f"Error collecting tweets for {query}: {e}")
            # This will print the 403 error if your plan isn't high enough
        
        return pd.DataFrame(tweets_list)

    def collect_all(self):
        """Collect and merge all topics"""
        all_data = []
        for topic in self.topics:
            df = self.collect_topic(topic)
            all_data.append(df)

        if not all_data or all(df.empty for df in all_data):
            print("No tweets collected.")
            return pd.DataFrame() # Return an empty DataFrame

        combined = pd.concat(all_data, ignore_index=True)
        print(f"\nTotal collected before cleaning: {len(combined)}")

        # Drop duplicates
        combined.drop_duplicates(subset=["text"], inplace=True)
        combined = combined[combined['text'].notna()]
        combined.reset_index(drop=True, inplace=True)

        print(f"✅ After cleaning: {len(combined)} tweets")

        # Save output
        os.makedirs("data/raw", exist_ok=True)
        filename = f"data/raw/x_tweets_sentiment_{datetime.now().strftime('%Y%m%d_%H%M')}.csv"
        combined.to_csv(filename, index=False)
        print(f"\n💾 Saved dataset → {filename}")

        return combined


if __name__ == "__main__":
    # Load environment variables
    load_dotenv('Data/.env')
    
    # API v2 uses the Bearer Token for authentication
    bearer_token = os.getenv('BEARER_TOKEN')
    
    if not bearer_token:
        print("❌ Twitter BEARER_TOKEN not found in .env file")
        exit(1)
    
    # Initialize Twitter API v2
    # This is the main change: tweepy.Client instead of tweepy.API
    client = tweepy.Client(bearer_token)
    
    topics = [
        "AI tools OR artificial intelligence tools",
        "electric vehicles OR EV cars",
        "mental health OR self care",
        "movies OR films OR cinema",
        "technology OR tech innovations"
    ]

    scraper = TwitterDataCollector(topics, max_tweets_per_topic=100, client=client)
    df = scraper.collect_all()

    # --- ROBUSTNESS FIX ---
    # Add a check to see if the DataFrame is empty before trying to print it
    if not df.empty:
        print("\n📊 Sample Data:")
        print(df[['topic', 'username', 'text']].head(10).to_string(index=False))
        print(f"\n✅ Total tweets collected: {df.shape[0]}")
    else:
        print("\n📊 No data collected, so no sample to show.")