"""
Scraping Module - Week 1
Drug Consumption Data Collection
"""

import requests
from bs4 import BeautifulSoup
import pandas as pd
from datetime import datetime
import os

def scrape_drug_news(url="https://news.google.com/rss/search?q=drug%20consumption&hl=en-US&gl=US&ceid=US:en"):
    """Scrape news about drug consumption (flux RSS)"""
    headers = {"User-Agent": "Mozilla/5.0"}
    print(f"Fetching news from {url}...")

    response = requests.get(url, headers=headers, timeout=20)
    if response.status_code != 200:
        print("Failed to retrieve page")
        return None

    soup = BeautifulSoup(response.content, "xml")
    news_items = [{"headline": item.title.get_text(strip=True),
                   "timestamp": item.pubDate.get_text(strip=True) if item.pubDate else datetime.now().strftime("%Y-%m-%d"),
                   "link": item.link.get_text(strip=True) if item.link else None}
                  for item in soup.find_all("item") if item.title]

    return pd.DataFrame(news_items)

def main():
    df = scrape_drug_news()
    if df is not None and not df.empty:
        print(f"Scraped {len(df)} articles")
        os.makedirs("data", exist_ok=True)
        df.to_csv("data/drug_news.csv", index=False)
        print("Saved to data/drug_news.csv")
    else:
        print("No articles found")

if __name__ == "__main__":
    main()
