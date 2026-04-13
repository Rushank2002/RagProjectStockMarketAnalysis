import json

def load_stocks():
    with open('data/stocks.json', 'r') as f:
        return json.load(f)