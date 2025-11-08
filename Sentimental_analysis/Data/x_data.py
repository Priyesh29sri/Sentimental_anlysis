import requests, os
from dotenv import load_dotenv
import urllib.parse

load_dotenv('Data/.env')

BEARER_TOKEN = os.getenv("BEARER_TOKEN")
if not BEARER_TOKEN:
    raise Exception("BEARER_TOKEN not found in .env")

# Decode if URL encoded
BEARER_TOKEN = urllib.parse.unquote(BEARER_TOKEN)

def get_tweets(query, count=10):
    headers = {"Authorization": f"Bearer {BEARER_TOKEN}"}
    url = "https://api.twitter.com/2/tweets/search/recent"
    params = {"query": query, "tweet.fields": "created_at,lang,public_metrics", "max_results": min(count, 100)}

    r = requests.get(url, headers=headers, params=params)
    if r.status_code != 200:
        print("❌ Error:", r.text)
        return []
    data = r.json()
    tweets = []
    for t in data.get("data", []):
        tweets.append({
            'text': t['text'],
            'created_at': t['created_at'],
            'lang': t.get('lang', 'en'),
            'metrics': t.get('public_metrics', {})
        })
    return tweets


if __name__ == "__main__":
    topics = [
        "AI tools OR artificial intelligence tools",
        "electric vehicles OR EV cars",
        "mental health OR self care",
        "movies OR films OR cinema",
        "technology OR tech innovations"
    ]

    all_tweets = []
    for topic in topics:
        print(f"Collecting tweets for: {topic}")
        tweets = get_tweets(f"({topic}) lang:en", 20)
        for tweet in tweets:
            tweet['topic'] = topic
        all_tweets.extend(tweets)

    import pandas as pd
    df = pd.DataFrame(all_tweets)
    if not df.empty:
        df.to_csv("tweets_data.csv", index=False)
        print(f"Saved {len(df)} tweets to tweets_data.csv")
        print(df.head())
    else:
        print("No tweets collected.")