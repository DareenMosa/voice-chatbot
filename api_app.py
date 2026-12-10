"""FastAPI Application exposing the Clinical RAG Medical Consultation Agent."""

import os
import sys
import time
from typing import Optional, Dict, Any
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# Ensure imports work from voice_chatbot subdirectory
current_dir = os.path.dirname(os.path.abspath(__file__))
voice_chatbot_dir = os.path.join(current_dir, "voice_chatbot")
sys.path.insert(0, current_dir)
sys.path.insert(0, voice_chatbot_dir)

try:
    from voice_chatbot.rag_agent import RAGMedicalAgent, MedicalKnowledgeBase
except ImportError as e:
    print(f"[ERROR] Import Error: {e}")
    sys.exit(1)

# Initialize FastAPI App
app = FastAPI(
    title="Clinical RAG Medical Consultation API",
    description="REST API for verifying and structuring natural clinical solutions using local medical knowledge bases.",
    version="1.0.0"
)

# Enable CORS for web integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables for RAG components
kb = None
agent = None

@app.on_event("startup")
def startup_event():
    """Load the FAISS knowledge base and initialize the agent on startup."""
    global kb, agent
    kb_dir = os.path.join(current_dir, "voice_chatbot", "vector_kb_faiss")
    
    print("[INFO] Initializing Medical Knowledge Base...")
    kb = MedicalKnowledgeBase(kb_dir=kb_dir)
    if kb.index is None:
        print("[WARNING] FAISS Knowledge base is not built or index.faiss missing!")
        
    print("[INFO] Initializing RAG Medical Agent...")
    # Read default model from environment or default to biomistral
    default_model = os.environ.get("OLLAMA_MODEL", "biomistral")
    agent = RAGMedicalAgent(kb, use_ollama=True, model_name=default_model)
    print(f"[SUCCESS] RAG Medical Agent initialized with model: {agent.model_name}")

# Request and Response schemas
class ConsultRequest(BaseModel):
    symptoms: str = Field(
        ..., 
        description="Patient natural language symptoms description.",
        example="Chest pain, especially during coughing or vomiting. Flu-like symptoms including fever, chills, and a sore throat."
    )
    model: Optional[str] = Field(
        None, 
        description="Optionally force a specific model (e.g. biomistral, meditron, or qwen2.5:0.5b).",
        example="biomistral"
    )

class ConsultResponse(BaseModel):
    success: bool = Field(True, example=True)
    status: str = Field(..., example="success")
    symptoms: str = Field(..., description="The query symptoms processed.")
    diagnosis: str = Field(..., description="A short condition or diagnosis summary phrase.")
    explanation: str = Field(..., description="The complete structured medical advice containing First Aid, Clinical Actions, and Lifestyle tips.")
    retrieved_sources: int = Field(..., description="Number of source documents matched in FAISS.")
    confidence: float = Field(..., description="Match confidence percentage.")
    severity_level: str = Field(..., description="Risk severity: CRITICAL, HIGH, or MODERATE.")
    danger_color: str = Field(..., description="Hex color representing risk level.")
    latency_seconds: float = Field(..., description="Execution latency in seconds.")

@app.get("/")
@app.get("/health")
def health_check() -> Dict[str, Any]:
    """Check API health status."""
    doc_count = len(kb.documents) if kb and getattr(kb, "documents", None) else 0
    return {
        "success": True,
        "status": "healthy",
        "service": "Clinical RAG Agent API",
        "documents": doc_count,
    }


def _run_consultation(payload: ConsultRequest) -> ConsultResponse:
    """Shared handler for clinical RAG consultation endpoints."""
    global agent
    if agent is None:
        raise HTTPException(status_code=503, detail="RAG Medical Agent is not initialized.")

    if not payload.symptoms.strip():
        raise HTTPException(status_code=400, detail="Symptoms field cannot be empty.")

    try:
        result = agent.generate_with_rag(payload.symptoms, force_model=payload.model)
        if result["status"] == "error":
            raise HTTPException(status_code=400, detail=result.get("message", "Validation error"))

        return ConsultResponse(
            success=True,
            status=result["status"],
            symptoms=result["symptoms"],
            diagnosis=result["diagnosis"],
            explanation=result["explanation"],
            retrieved_sources=result["retrieved_sources"],
            confidence=result["confidence"],
            severity_level=result["severity_level"],
            danger_color=result["danger_color"],
            latency_seconds=result["latency_seconds"],
        )
    except HTTPException:
        raise
    except Exception as e:
        print(f"[ERROR] Exception during consultation: {e}")
        raise HTTPException(status_code=500, detail=f"Internal Server Error: {str(e)}")


@app.post("/api/consult", response_model=ConsultResponse)
def consult(payload: ConsultRequest):
    """Analyze symptoms and return clinical recommendations."""
    return _run_consultation(payload)


@app.post("/diagnose", response_model=ConsultResponse)
def diagnose(payload: ConsultRequest):
    """Analyze emergency symptoms for the hospital doctor portal."""
    return _run_consultation(payload)
