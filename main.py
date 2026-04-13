

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
import json
from dotenv import load_dotenv

from services.stock_service import StockService
from services.llm_service import LLMService
from services.pdf_service import PDFService

load_dotenv()

app = FastAPI(title="Stock Analysis Dashboard API")

# ---------------------------
# CORS
# ---------------------------

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------
# Services
# ---------------------------

stock_service = StockService()
llm_service = LLMService()
pdf_service = PDFService()

# ---------------------------
# Models
# ---------------------------

class StockBasicInfo(BaseModel):
    symbol: str
    name: str
    price: float
    change: float
    change_percent: float


class StockDetailResponse(BaseModel):
    symbol: str
    name: str
    price: float
    change: float
    change_percent: float
    week_52_high: float
    week_52_low: float
    volume: int
    avg_volume: int
    chart_data: List[dict]


class StockAnalysisResponse(BaseModel):
    pros: List[str]
    cons: List[str]
    competitors: List[str]
    consumer_base: List[str]
    dependencies: List[str]


class NewsItem(BaseModel):
    title: str
    publisher: Optional[str]
    link: Optional[str]
    published: Optional[int]


# ---------------------------
# Health
# ---------------------------

@app.get("/")
async def root():
    return {"status": "running"}

@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "llm_status": llm_service.check_health()
    }

# ---------------------------
# Stocks List
# ---------------------------

@app.get("/stocks")
async def get_stocks():
    from data_loader import load_stocks
    return load_stocks()

# ---------------------------
# Stock Market Data (Yahoo only)
# ---------------------------

@app.get("/stock/{symbol}", response_model=StockDetailResponse)
async def get_stock_detail(symbol: str):
    try:
        stock_info = stock_service.get_stock_info(symbol)

        # print(f"\n--- MARKET DATA {symbol} ---\n")
        # print(json.dumps(stock_info, indent=2))
        # print("\n---------------------------\n")

        return stock_info

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ---------------------------
# Stock News (Yahoo only)
# ---------------------------

@app.get("/stock/{symbol}/news", response_model=List[NewsItem])
async def get_stock_news(symbol: str):
    try:
        return stock_service.get_stock_news(symbol)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ---------------------------
# Stock Analysis (LLM only)
# ---------------------------

@app.get("/stock/{symbol}/analysis", response_model=StockAnalysisResponse)
async def get_stock_analysis(symbol: str):
    try:
        result = await llm_service.generate_stock_analysis(symbol)
        return result

    except Exception as e:
        # print(f"LLM error: {e}")

        # Safe fallback that matches model exactly
        return {
            "pros": [],
            "cons": [],
            "competitors": [],
            "consumer_base": [],
            "dependencies": []
        }

# ---------------------------
# Chat
# ---------------------------

@app.post("/chat")
async def chat(message: dict):
    try:
        return await llm_service.chat_with_rag(
            message=message["message"],
            symbol=message["symbol"]
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ---------------------------
# PDF Upload
# ---------------------------

@app.post("/upload-pdf")
async def upload_pdf(file: UploadFile = File(...)):
    try:
        if not file.filename.endswith(".pdf"):
            raise HTTPException(status_code=400, detail="Only PDF allowed")

        file_path = await pdf_service.save_upload(file)
        result = await pdf_service.process_pdf(file_path)

        return {
            "message": "PDF processed",
            "chunks_created": result["chunks"]
        }

    except Exception as e:
        print(f"PDF upload error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# if __name__ == "__main__":
#     import uvicorn
#     uvicorn.run(app, host="0.0.0.0", port=9000)
