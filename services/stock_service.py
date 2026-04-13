

import yfinance as yf
from datetime import date, datetime, timedelta
from typing import Dict, List
import requests
# from yfinance import ticker
import pandas as pd

from ddgs import DDGS
import time

class StockService:
    CACHE_DURATION = timedelta(minutes=10)

    def __init__(self):
        self.cache: Dict[str, Dict] = {}
        self.stock_names = {
            "RELIANCE.NS": "Reliance Industries",
            "TCS.NS": "Tata Consultancy Services",
            "HDFCBANK.NS": "HDFC Bank",
            "INFY.NS": "Infosys",
            "ICICIBANK.NS": "ICICI Bank",
            "HINDUNILVR.NS": "Hindustan Unilever",
            "ITC.NS": "ITC Limited",
            "SBIN.NS": "State Bank of India",
            "BHARTIARTL.NS": "Bharti Airtel",
            "KOTAKBANK.NS": "Kotak Mahindra Bank",
            "LT.NS": "Larsen & Toubro",
            "ASIANPAINT.NS": "Asian Paints",
            "MARUTI.NS": "Maruti Suzuki",
            "AXISBANK.NS": "Axis Bank",
            "BAJFINANCE.NS": "Bajaj Finance",
            "WIPRO.NS": "Wipro",
            "ULTRACEMCO.NS": "UltraTech Cement",
            "NESTLEIND.NS": "Nestle India",
            "TITAN.NS": "Titan Company",
            "POWERGRID.NS": "Power Grid Corporation",
            "NTPC.NS": "NTPC Limited",
            "JSWSTEEL.NS": "JSW Steel",
            "TATASTEEL.NS": "Tata Steel",
            "HCLTECH.NS": "HCL Technologies"
        }

    # -----------------------------
    # Cache Helpers
    # -----------------------------

    def _is_cache_valid(self, symbol: str) -> bool:
        if symbol not in self.cache:
            return False

        cached_time = self.cache[symbol]["timestamp"]
        return datetime.now() - cached_time < self.CACHE_DURATION

    # -----------------------------
    # Market Data (1 Yahoo Hit)
    # -----------------------------

    def get_stock_info(self, symbol: str) -> Dict:

        if self._is_cache_valid(symbol):
            # print(f"Serving {symbol} from cache")
            return self.cache[symbol]["data"]

        # print(f"Yahoo hit: yearly market data {symbol}")

        try:
            TODAY= date.today().strftime("%Y-%m-%d")
            START = pd.to_datetime(TODAY)-pd.DateOffset(365)
            # print(f"Fetching data for {symbol} from Yahoo Finance")
            data = yf.download(symbol, start=START, end=TODAY)
            # data = ticker.history(period="1y", interval="1d")
            # print(data)
            data = pd.DataFrame(data)
            # print(f"Data fetched for {symbol}: {len(data)} rows {data}")

            if data.empty:
                raise Exception("No market data found")

        except Exception as e:
            # print(f"Yahoo error for {symbol}: {e}")
            raise Exception("No market data found")

        latest = data.iloc[-1]
        previous = data.iloc[-2] if len(data) > 1 else latest

        result = {
            "symbol": symbol,
            "name": self.stock_names.get(symbol, symbol),

            # Core metrics
            "price": float(latest["Close"]),
            "change": float(latest["Close"] - previous["Close"]),
            "change_percent": float(
                ((latest["Close"] - previous["Close"]) / previous["Close"]) * 100
            ),

            # Derived from same dataset
            "week_52_high": float(data["High"].max()),
            "week_52_low": float(data["Low"].min()),
            "volume": int(latest["Volume"]),
            "avg_volume": int(data["Volume"].mean()),

            # Chart data built from same 1-year dataset
            "chart_data": [
                {
                    "date": str(index.date()),
                    "price": float(row["Close"])
                }
                for index, row in data.iterrows()
            ]
        }

        # Save to cache
        self.cache[symbol] = {
            "data": result,
            "timestamp": datetime.now()
        }

        return result

    # -----------------------------
    # News (2nd Yahoo Hit)
    # -----------------------------

    def parse_date(date_val):
        if not date_val:
            return None

        if isinstance(date_val, datetime):
            return int(time.mktime(date_val.timetuple()))

        if isinstance(date_val, str):
            try:
                dt = datetime.fromisoformat(date_val.replace("Z", "+00:00"))
                return int(time.mktime(dt.timetuple()))
            except:
                return None

        return None


    def get_stock_news(self, symbol: str) -> List[Dict]:
        company_name = self.stock_names.get(symbol, symbol)

        queries = [
            # f"{company_name} news",
            # f"{company_name} earnings results",
            # f"{company_name} business news"
            f'"{company_name}" earnings -sports -game -review',
            f'("{company_name}" OR "sister_company_name" OR "parent_company_name") (news OR earnings OR results)',
            f'"{company_name}" ("sector" OR "industry" OR "market" OR "regulation" OR "competition")',
            f'"{company_name}" (earnings OR revenue OR profit OR loss OR acquisition OR merger OR investment)'

        ]

        for query in queries:
            for attempt in range(2):
                try:
                    time.sleep(0.7)

                    with DDGS() as ddgs:
                        news_results = ddgs.news(query, max_results=5)

                        results = []
                        for item in news_results:
                            title = item.get("title")
                            if not title:
                                continue

                            results.append({
                                "title": title,
                                "publisher": item.get("source"),
                                "link": item.get("url"),
                                "published": StockService.parse_date(item.get("date"))
                            })

                        if results:
                            return results[:5]

                except Exception as e:
                    print(f"DDG error (query='{query}', attempt={attempt+1}): {e}")
                    time.sleep(1)

        return []
    
    
    # -----------------------------
    # Available Stocks
    # -----------------------------

    def get_available_stocks(self) -> List[Dict]:
        return [
            {
                "symbol": symbol,
                "name": name
            }
            for symbol, name in self.stock_names.items()
        ]
