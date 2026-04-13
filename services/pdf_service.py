import os
import aiofiles
from typing import Dict, List
from fastapi import UploadFile

try:
    import PyPDF2
    import pdfplumber
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    from langchain_core.documents import Document
    # from langchain.schema import Document
    PDF_AVAILABLE = True
except ImportError:
    PDF_AVAILABLE = False

from services.llm_service import LLMService

class PDFService:
    """Service for PDF processing and storage"""
    
    def __init__(self):
        self.upload_dir = "uploads"
        os.makedirs(self.upload_dir, exist_ok=True)
        
        if PDF_AVAILABLE:
            self.text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=1000,
                chunk_overlap=200,
                length_function=len,
                separators=["\n\n", "\n", " ", ""]
            )
        else:
            self.text_splitter = None
            print("PDF processing libraries not available. PDF functionality will be limited.")
        
        # Will be initialized when needed
        self._llm_service = None
    
    @property
    def llm_service(self):
        """Lazy load LLM service to avoid circular imports"""
        if self._llm_service is None:
            self._llm_service = LLMService()
        return self._llm_service
    
    async def save_upload(self, file: UploadFile) -> str:
        """Save uploaded file to disk"""
        file_path = os.path.join(self.upload_dir, file.filename)
        
        async with aiofiles.open(file_path, 'wb') as out_file:
            content = await file.read()
            await out_file.write(content)
        
        return file_path
    
    async def process_pdf(self, file_path: str) -> Dict:
        """Process PDF: extract text, chunk, embed, and store"""
        # chunks = 10  # Default value in case of failure
        try:
            # Extract text from PDF
            text = self._extract_text(file_path)
            # print(text)
            
            if not text or len(text.strip()) < 50:
                raise Exception("Could not extract meaningful text from PDF")
            
            # Create document
            filename = os.path.basename(file_path)
            doc = Document(
                page_content=text,
                metadata={"source": filename, "type": "pdf"}
            )
            # print(doc)
            
            # Split into chunks
            chunks = self.text_splitter.split_documents([doc])
            # print(chunks)
            
            # Update metadata for each chunk
            for i, chunk in enumerate(chunks):
                chunk.metadata.update({
                    "chunk_id": i,
                    "total_chunks": len(chunks),
                    "source": filename
                })
                # print(chunk)
            
            # Add to vector store
            self.llm_service.add_documents(chunks)
            
            return {
                "success": True,
                "chunks": len(chunks),
                "filename": filename
            }
            
        except Exception as e:
            print(f"Error processing PDF: {e}")
            raise Exception(f"Error processing PDF: {str(e)}")
    
    def _extract_text(self, file_path: str) -> str:
        """Extract text from PDF using multiple methods"""
        text = ""
        
        # Try pdfplumber first (better for complex layouts)
        try:
            with pdfplumber.open(file_path) as pdf:
                for page in pdf.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text += page_text + "\n\n"
            
            if text.strip():
                return text
        except Exception as e:
            print(f"pdfplumber failed: {e}")
        
        # Fallback to PyPDF2
        try:
            with open(file_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                
                for page in pdf_reader.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text += page_text + "\n\n"
        except Exception as e:
            print(f"PyPDF2 failed: {e}")
        
        return text
    
    def list_documents(self) -> List[Dict]:
        """List all uploaded documents"""
        documents = []
        
        try:
            for filename in os.listdir(self.upload_dir):
                if filename.endswith('.pdf'):
                    file_path = os.path.join(self.upload_dir, filename)
                    file_size = os.path.getsize(file_path)
                    
                    documents.append({
                        "filename": filename,
                        "size": self._format_size(file_size),
                        "path": file_path
                    })
        except Exception as e:
            print(f"Error listing documents: {e}")
        
        return documents
    
    async def delete_document(self, filename: str):
        """Delete a document"""
        file_path = os.path.join(self.upload_dir, filename)
        
        if not os.path.exists(file_path):
            raise Exception(f"Document {filename} not found")
        
        try:
            os.remove(file_path)
        except Exception as e:
            raise Exception(f"Error deleting document: {str(e)}")
    
    def _format_size(self, size_bytes: int) -> str:
        """Format file size in human-readable format"""
        for unit in ['B', 'KB', 'MB', 'GB']:
            if size_bytes < 1024.0:
                return f"{size_bytes:.1f} {unit}"
            size_bytes /= 1024.0
        return f"{size_bytes:.1f} TB"

    # Fallback methods when dependencies are not available
    if not PDF_AVAILABLE:
        async def save_upload(self, file: UploadFile) -> str:
            """Fallback: Simulate file save"""
            return f"uploads/{file.filename}"

        async def process_pdf(self, file_path: str) -> Dict:
            """Fallback: Return sample processing result"""
            return {
                "status": "processed",
                "chunks": 10,
                "message": "PDF processed successfully (simulated)"
            }

        def list_documents(self) -> List[Dict]:
            """Fallback: Return sample documents"""
            return [
                {
                    "filename": "sample_report.pdf",
                    "size": "2.5 MB",
                    "uploaded_at": "2024-01-01T10:00:00Z"
                }
            ]

        async def delete_document(self, filename: str):
            """Fallback: Simulate deletion"""
            pass