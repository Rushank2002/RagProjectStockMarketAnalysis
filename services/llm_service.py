import os
from typing import List, Dict
import requests
import re

try:
    from langchain_community.embeddings import HuggingFaceEmbeddings
    from langchain_community.vectorstores import FAISS
    # from langchain.text_splitter import RecursiveCharacterTextSplitter
    # from langchain.schema import Document
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    from langchain_core.documents import Document
    LANGCHAIN_AVAILABLE = True
except ImportError:
    LANGCHAIN_AVAILABLE = False
    # Stub classes
    class Document:
        def __init__(self, page_content, metadata=None):
            self.page_content = page_content
            self.metadata = metadata or {}

import json
class LLMService:
    """Service for LLM interactions and RAG"""
    
    def __init__(self):
        # print("i am here 2")
        self.ollama_base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        self.model_name = os.getenv("OLLAMA_MODEL", "mistral")
        
        if LANGCHAIN_AVAILABLE:
            # Initialize embeddings
            self.embeddings = HuggingFaceEmbeddings(
                model_name="sentence-transformers/all-MiniLM-L6-v2"
            )
            # print(self.embeddings)
            
            # Vector store path
            self.vector_store_path = "vector_store"
            os.makedirs(self.vector_store_path, exist_ok=True)
            
            # Load or initialize vector store
            self.vector_store = self._load_vector_store()
        else:
            self.embeddings = None
            self.vector_store_path = None
            self.vector_store = None
    
    def _load_vector_store(self):
        """Load existing vector store or create new one"""
        index_path = os.path.join(self.vector_store_path, "index.faiss")
        
        if os.path.exists(index_path):
            try:
                return FAISS.load_local(
                    self.vector_store_path,
                    self.embeddings,
                    allow_dangerous_deserialization=True
                )
            except Exception as e:
                print(f"Error loading vector store: {e}")
        
        # Create empty vector store
        return FAISS.from_texts(
            ["initialization"],
            self.embeddings,
            metadatas=[{"source": "init"}]
        )
    
    def save_vector_store(self):
        """Save vector store to disk"""
        try:
            self.vector_store.save_local(self.vector_store_path)
        except Exception as e:
            print(f"Error saving vector store: {e}")
    
    def add_documents(self, documents: List[Document]):
        """Add documents to vector store"""
        if documents:
            self.vector_store.add_documents(documents)
            self.save_vector_store()
    
    def check_health(self) -> str:
        """Check if Ollama is running and model is available"""
        try:
            response = requests.get(f"{self.ollama_base_url}/api/tags", timeout=2)
            if response.status_code == 200:
                models = response.json().get("models", [])
                model_names = [m.get("name", "") for m in models]
                if any(self.model_name in name for name in model_names):
                    return "healthy"
                else:
                    return f"model {self.model_name} not found"
            return "ollama not responding"
        except Exception as e:
            return f"error: {str(e)}"
    async def generate_business_insights(self, symbol: str):
        """Generate competitors, dependencies, and consumer base using LLM"""
        prompt = f"""For the company with stock symbol {symbol}, provide:
        1. Top 3-5 competitors
        2. Key dependencies (suppliers, key partners)
        3. Consumer base (target customers)

        Return as JSON with keys: competitors, dependencies, consumer_base"""

        response = await self.call_local_llm(prompt)
        return json.loads(response)
#     async def generate_pros_cons(self, symbol: str) -> Dict:
#         """Generate pros and cons for a stock"""
#         prompt = f"""Analyze the stock {symbol} and provide exactly 5 pros (advantages/positive points) and 5 cons (disadvantages/risks).

# Format your response as JSON:
# {{
#   "pros": ["point 1", "point 2", "point 3", "point 4", "point 5"],
#   "cons": ["point 1", "point 2", "point 3", "point 4", "point 5"]
# }}

# Be specific and analytical. Focus on financial health, market position, growth potential, risks, and competitive landscape."""
        
#         try:
#             response = await self._call_ollama(prompt)
            
#             # Try to parse JSON from response
#             try:
#                 # Find JSON in response
#                 start_idx = response.find('{')
#                 end_idx = response.rfind('}') + 1
#                 if start_idx != -1 and end_idx > start_idx:
#                     json_str = response[start_idx:end_idx]
#                     result = json.loads(json_str)
                    
#                     # Ensure we have exactly 5 of each
#                     pros = result.get("pros", [])[:5]
#                     cons = result.get("cons", [])[:5]
                    
#                     # Pad if needed
#                     while len(pros) < 5:
#                         pros.append(f"Analysis point {len(pros) + 1}")
#                     while len(cons) < 5:
#                         cons.append(f"Risk factor {len(cons) + 1}")
                    
#                     return {"pros": pros, "cons": cons}
#             except json.JSONDecodeError:
#                 pass
            
#             # Fallback: parse from text
#             return self._parse_pros_cons_from_text(response)
            
#         except Exception as e:
#             print(f"Error generating pros/cons: {e}")
#             # Return default response
#             return {
#                 "pros": [
#                     "Established market presence",
#                     "Strong brand recognition",
#                     "Diversified revenue streams",
#                     "Solid financial performance",
#                     "Innovation focus"
#                 ],
#                 "cons": [
#                     "Market competition",
#                     "Regulatory challenges",
#                     "Economic sensitivity",
#                     "Valuation concerns",
#                     "Execution risks"
#                 ]
#             }
    async def generate_stock_analysis(self, symbol: str) -> Dict:
        prompt = f"""
                You MUST return ONLY raw valid JSON.
                No explanation.
                No markdown.
                No text before or after JSON.
                No trailing commas.

                Analyze the Indian stock {symbol} and provide:

                1. Exactly 5 Pros (advantages)
                2. Exactly 5 Cons (risks)
                3. Top 5 Competitors
                4. Consumer Base
                5. Key Dependencies

                Return JSON in this exact format:

                {{
                "pros": [],
                "cons": [],
                "competitors": [],
                "consumer_base": [],
                "dependencies": []
                }}
                """

        try:

            response = await self._call_ollama(prompt)

            # Extract first valid JSON block safely
            json_match = re.search(r'\{.*\}', response, re.DOTALL)

            if not json_match:
                raise Exception("No JSON found in LLM response")

            json_str = json_match.group(0)

            try:
                result = json.loads(json_str)
            except json.JSONDecodeError as e:
                # print("RAW LLM RESPONSE:")
                # print(response)
                raise e

            return {
                "pros": result.get("pros", [])[:5],
                "cons": result.get("cons", [])[:5],
                "competitors": result.get("competitors", [])[:5],
                "consumer_base": result.get("consumer_base", [])[:5],
                "dependencies": result.get("dependencies", [])[:5],
            }


        except Exception as e:
            # print(f"Error generating analysis for {symbol}: {e}")
            return {
                "pros": ["Analysis unavailable (LLM Timeout)", "Please try again later"],
                "cons": ["Analysis unavailable (LLM Timeout)"],
                "competitors": ["N/A"],
                "consumer_base": ["N/A"],
                "dependencies": ["N/A"]
            }

    async def generate_key_metrics(self, symbol: str) -> Dict:
        """Generate key financial metrics using LLM"""
        # Try to find relevant docs first
        context = ""
        if self.vector_store:
            try:
                relevant_docs = self.vector_store.similarity_search(f"{symbol} financial metrics market cap pe ratio", k=2)
                context = "\n".join([doc.page_content for doc in relevant_docs if doc.page_content != "initialization"])
            except Exception:
                pass

        prompt = f"""For stock {symbol}, provide the following metrics based on the context or your knowledge:
        1. Market Cap (e.g., $2.5T)
        2. P/E Ratio (e.g., 30.5)
        3. Dividend Yield (e.g., 0.5%)
        4. 52W High (e.g., 150.00)
        5. 52W Low (e.g., 100.00)

        Context: {context}

        Return as JSON with keys: market_cap, pe_ratio, dividend_yield, week_52_high, week_52_low.
        Use "N/A" if unknown. Numeric values should be numbers if possible."""

        try:
            response = await self._call_ollama(prompt)
            
            start_idx = response.find('{')
            end_idx = response.rfind('}') + 1
            if start_idx != -1 and end_idx > start_idx:
                return json.loads(response[start_idx:end_idx])
        except Exception as e:
            # print(f"Error generating key metrics for {symbol}: {e}")
            pass
            
        return {}

    async def chat_with_rag(self, message: str, symbol: str) -> Dict:
        """Chat with RAG support"""
        try:
            # Retrieve relevant documents
            relevant_docs = self.vector_store.similarity_search(
                f"{symbol} {message}",
                k=2
            )
            seen = set()
            unique_docs = []

            for doc in relevant_docs:
                if doc.page_content not in seen:
                    unique_docs.append(doc)
                    seen.add(doc.page_content)

            relevant_docs = unique_docs
            MAX_CHARS = 1500
            print(f"llm start 1 {len(relevant_docs)} relevant documents for RAG chat.llm end 1")
            # Build context from retrieved documents
            context = "\n\n".join([
                f"Source: {doc.metadata.get('source', 'Unknown')}\n{doc.page_content[:500]}"
                for doc in relevant_docs
                if doc.page_content != "initialization"
            ])
            print(f"llm start 2 context built for RAG chat. {context}.llm end 2")
            
            context = context[:MAX_CHARS]
            # Build prompt
            if context:
                prompt = f"""You are a financial analyst assistant. Use the following context from financial documents to answer the question about {symbol}.

Context:
{context}

Question: {message}

Provide a detailed, analytical response based on the context. If the context doesn't contain relevant information, say so and provide general analysis."""
            else:
                prompt = f"""You are a financial analyst assistant. Answer this question about {symbol}:

Question: {message}

Provide a detailed, analytical response based on your knowledge of financial markets and stock analysis."""
            
            # Get LLM response
            response = await self._call_ollama(prompt)
            
            # Extract sources
            sources = [doc.metadata.get('source', 'Unknown') for doc in relevant_docs
                      if doc.page_content != "initialization"]
            
            return {
                "response": response,
                "sources": list(set(sources))[:3]  # Unique sources, max 3
            }
            
        except Exception as e:
            # print(f"Error in chat: {e}")
            return {
                "response": f"I apologize, but I encountered an error processing your request: {str(e)}",
                "sources": []
            }
    
    async def _call_ollama(self, prompt: str) -> str:
        """Call Ollama API for text generation"""
        try:
            url = f"{self.ollama_base_url}/api/generate"
            payload = {
                "model": self.model_name,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "num_predict": 300,
                    "temperature": 0.3,
                    "num_ctx": 4096
                }
            }
            try:
                # print("in try catch")
                response = requests.post(url, json=payload, timeout=300)
                # print(response)
                if response.status_code == 200:
                    response_json = response.json()
                    return response_json.get("response", "")
                else:
                    raise Exception(f"Ollama API returned status code {response.status_code}")
            except requests.exceptions.Timeout:
                raise Exception("Request timed out. The model might be loading for the first time.")
            except Exception as e:
                raise Exception(f"Error calling Ollama: {str(e)}")
                
        except requests.exceptions.Timeout:
            raise Exception("Request timed out. The model might be loading for the first time.")
        except Exception as e:
            raise Exception(f"Error calling Ollama: {str(e)}")
    
    def _parse_pros_cons_from_text(self, text: str) -> Dict:
        """Parse pros and cons from unstructured text"""
        pros = []
        cons = []

        lines = text.split('\n')
        current_section = None

        for line in lines:
            line = line.strip()

            # Detect section headers
            if 'pros' in line.lower() and 'cons' not in line.lower():
                current_section = 'pros'
                continue
            elif 'cons' in line.lower():
                current_section = 'cons'
                continue

            # Extract bullet points or numbered items
            if line and current_section:
                # Remove common prefixes
                cleaned = line.lstrip('•-*123456789. ')
                if len(cleaned) > 10:  # Reasonable length
                    if current_section == 'pros':
                        pros.append(cleaned)
                    else:
                        cons.append(cleaned)

        # Ensure we have exactly 5 of each
        pros = pros[:5]

    # Fallback methods when dependencies are not available
    if not LANGCHAIN_AVAILABLE:
        def check_health(self) -> str:
            """Fallback: Return health status"""
            return "limited"

        async def generate_pros_cons(self, symbol: str) -> Dict:
            """Fallback: Return sample pros and cons"""
            return {
                "pros": [
                    "Strong market position",
                    "Consistent revenue growth",
                    "Innovative product portfolio",
                    "Experienced management team",
                    "Solid financial performance"
                ],
                "cons": [
                    "Market competition",
                    "Economic uncertainty",
                    "Regulatory challenges",
                    "Supply chain risks",
                    "Currency fluctuations"
                ]
            }

        async def chat_with_rag(self, message: str, symbol: str) -> Dict:
            """Fallback: Return sample response"""
            return {
                "response": f"Thank you for your question about {symbol}. This is a sample response since the full LLM service is not available.",
                "sources": []
            }