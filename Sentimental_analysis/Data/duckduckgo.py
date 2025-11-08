from ddgs import DDGS
import pandas as pd
import os

def search_duckduckgo(query, max_results=30):
    print(f"🔍 Searching DuckDuckGo for: {query}")
    results = []
    with DDGS() as ddgs:
        for r in ddgs.text(query, max_results=max_results):
            results.append({
                "title": r.get("title"),
                "link": r.get("href"),
                "snippet": r.get("body"),
                "platform": "web",
                "query": query
            })
    df = pd.DataFrame(results)
    print(f"✅ Collected {len(df)} search snippets.")
    return df

if __name__ == "__main__":
    topics = ["electric vehicles", "AI tools", "mental health"]
    all_data = pd.concat([search_duckduckgo(topic, 50) for topic in topics], ignore_index=True)
    os.makedirs("data/raw", exist_ok=True)
    all_data.to_csv("data/raw/web_duckduckgo.csv", index=False)
    print("💾 Saved to data/raw/web_duckduckgo.csv")
