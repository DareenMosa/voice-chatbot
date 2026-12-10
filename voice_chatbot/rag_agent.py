"""RAG-based Medical Diagnosis Agent using FAISS vector retrieval and Ollama."""

import os
import pickle
import time
from typing import Dict, List, Optional
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss
import requests

class MedicalKnowledgeBase:
    """FAISS-based medical knowledge base for RAG."""
    
    def __init__(self, kb_dir: str = os.path.join(os.path.dirname(os.path.abspath(__file__)), "vector_kb_faiss"), 
                 model_name: str = "all-MiniLM-L6-v2"):
        """Initialize and load the FAISS database."""
        self.kb_dir = kb_dir
        self.model_name = model_name
        self.index = None
        self.documents: List[Dict] = []
        self.encoder = None
        self.load_index()

    def load_index(self):
        """Load index and documents from directory."""
        index_path = os.path.join(self.kb_dir, "index.faiss")
        docs_path = os.path.join(self.kb_dir, "documents.pkl")
        
        if os.path.exists(index_path) and os.path.exists(docs_path):
            try:
                print(f"[INFO] Loading FAISS index from {index_path}...")
                self.index = faiss.read_index(index_path)
                with open(docs_path, "rb") as f:
                    self.documents = pickle.load(f)
                print(f"[SUCCESS] Loaded {len(self.documents)} documents from FAISS KB.")
                
                print(f"[INFO] Loading SentenceTransformer: {self.model_name}...")
                self.encoder = SentenceTransformer(self.model_name)
            except Exception as e:
                print(f"[ERROR] Error loading FAISS database: {e}")
        else:
            print(f"[WARNING] FAISS KB not found at {self.kb_dir}. RAG retrieval will be inactive until built.")

    def retrieve(self, query: str, top_k: int = 3) -> List[Dict]:
        """Retrieve top-k most relevant Q&A records."""
        if self.index is None or self.encoder is None:
            return []
        
        try:
            # Encode query
            query_vector = self.encoder.encode([query], convert_to_numpy=True).astype("float32")
            
            # Search FAISS index
            distances, indices = self.index.search(query_vector, top_k)
            
            results = []
            for i, idx in enumerate(indices[0]):
                if idx < 0 or idx >= len(self.documents):
                    continue
                # Calculate similarity score from L2 distance (higher score = closer)
                score = float(1.0 / (1.0 + distances[0][i]))
                if score > 0.15:  # Similarity threshold
                    results.append({
                        "content": f"Patient symptoms: {self.documents[idx]['question']}\nDoctor solution: {self.documents[idx]['answer']}",
                        "score": score,
                        "metadata": {
                            "source": self.documents[idx].get("source", "Unknown"),
                            "question": self.documents[idx]["question"],
                            "answer": self.documents[idx]["answer"]
                        }
                    })
            return results
        except Exception as e:
            print(f"❌ Retrieval error: {e}")
            return []


class RAGMedicalAgent:
    """RAG-based medical diagnosis agent with modular Ollama LLMs."""
    
    def __init__(self, knowledge_base: MedicalKnowledgeBase, use_ollama: bool = True, model_name: str = "biomistral"):
        """Initialize RAG agent with knowledge base and default model."""
        self.knowledge_base = knowledge_base
        self.use_ollama = use_ollama
        self.model_name = model_name
        self.conversation_history: List[Dict] = []
        self.available_models = []
        
        if self.use_ollama:
            self._init_ollama()

    def _init_ollama(self):
        """Initialize Ollama connection and fetch available models."""
        ollama_host = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
        try:
            response = requests.get(f"{ollama_host}/api/tags", timeout=5)
            if response.status_code == 200:
                models_data = response.json().get("models", [])
                self.available_models = [m["name"] for m in models_data]
                print(f"[SUCCESS] Connected to Ollama at {ollama_host}. Available models: {self.available_models}")
                
                # Verify if requested model is present; if not, print warning and use fallback
                # Allow matching base names (e.g., 'biomistral:latest' matches 'biomistral')
                matched_model = None
                for m in self.available_models:
                    if self.model_name in m or m in self.model_name:
                        matched_model = m
                        break
                
                if matched_model:
                    self.model_name = matched_model
                    print(f"[INFO] Configured Ollama to use model: {self.model_name}")
                elif self.available_models:
                    fallback = self.available_models[0]
                    print(f"[WARNING] Model '{self.model_name}' not pulled. Falling back to: {fallback}")
                    self.model_name = fallback
            else:
                print(f"[WARNING] Ollama server returned status {response.status_code}. Fallback active.")
                self.use_ollama = False
        except Exception as e:
            print(f"[WARNING] Ollama not running at {ollama_host}. Using fallback retrieval logic: {e}")
            self.use_ollama = False

    def set_model(self, model_name: str):
        """Switch model to biomistral or meditron dynamically."""
        self.model_name = model_name
        if self.use_ollama:
            self._init_ollama()

    def generate_with_rag(self, symptoms: str, force_model: Optional[str] = None) -> Dict:
        """Generate clinical solution using RAG context and Ollama."""
        start_time = time.time()
        if not symptoms.strip():
            return {
                "status": "error",
                "message": "Please provide symptoms",
                "diagnosis": None,
                "explanation": None
            }
        
        target_model = force_model or self.model_name
        if self.use_ollama and self.available_models:
            matched = False
            for m in self.available_models:
                if target_model in m or m in target_model:
                    target_model = m
                    matched = True
                    break
            if not matched:
                print(f"[WARNING] Requested model '{target_model}' not found in Ollama. Using fallback: {self.model_name}")
                target_model = self.model_name
        
        # 1. Retrieve top records
        retrieved_docs = self.knowledge_base.retrieve(symptoms, top_k=3)
        
        # 2. Build context
        context = self._build_context(retrieved_docs)
        
        # 3. Generate response using LLM or Fallback
        if self.use_ollama:
            response = self._generate_with_ollama(symptoms, context, target_model)
        else:
            response = self._generate_fallback(symptoms, retrieved_docs)
            
        latency = time.time() - start_time
        
        # Calculate diagnostics
        diagnosis = self._extract_diagnosis(response, retrieved_docs)
        confidence = self._calculate_confidence(retrieved_docs)
        severity = self._assess_severity(symptoms, response)
        danger_color = self._get_danger_color(symptoms, severity)
        
        # Store in conversation history
        self.conversation_history.append({
            "role": "user",
            "content": symptoms,
            "type": "symptoms"
        })
        self.conversation_history.append({
            "role": "agent",
            "content": response,
            "type": "diagnosis",
            "model_used": target_model if self.use_ollama else "Fallback_RAG"
        })
        
        return {
            "status": "success",
            "symptoms": symptoms,
            "diagnosis": diagnosis,
            "explanation": response,
            "retrieved_sources": len(retrieved_docs),
            "confidence": confidence,
            "severity_level": severity,
            "danger_color": danger_color,
            "latency_seconds": round(latency, 2)
        }

    def _build_context(self, documents: List[Dict]) -> str:
        """Build structured context from retrieved database records."""
        if not documents:
            return "No matching clinical cases found in the local knowledge base."
        
        context = "Here are matching patient queries and doctor solutions from our local clinical database:\n\n"
        for i, doc in enumerate(documents, 1):
            meta = doc["metadata"]
            context += f"--- Clinical Record {i} (Source: {meta['source']}) ---\n"
            context += f"Patient Symptoms: {meta['question']}\n"
            context += f"Doctor's Advice & Treatment: {meta['answer']}\n\n"
        return context

    def _generate_with_ollama(self, symptoms: str, context: str, model_name: str) -> str:
        """Query Ollama with a strict formatting prompt preventing hallucinations."""
        ollama_host = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
        
        system_prompt = """You are a highly structured and safe clinical assistant.
Your instructions:
1. Formulate your response STRICTLY based on the retrieved local clinical records and common-sense safety.
2. If the context does not match the symptoms, provide general first aid and recommend a doctor. Do not hallucinate treatments.
3. NEVER include any patient personal details, demographics (such as age, gender, occupation, etc.), or individual case history.
4. Structure your response EXACTLY with these 4 sections:

### Immediate First Aid:
[Provide 2-3 short, actionable, bulleted first-aid actions based on the records.]

### Recommended Clinical Actions:
[List ONLY the clinical solutions, tests, checks, or instructions the doctor in the database recommends doing. Do NOT describe the patient's symptoms, history, age, gender, or details.]

### Lifestyle & Recovery Advice:
[Include friendly, natural recovery advice, such as: drinking warm/hot liquids, staying hydrated, resting, avoiding direct air conditioning draft, and sleeping.]

### Medical Disclaimer:
This is an AI-assisted consultation. This advice does not replace professional medical evaluations. If you experience severe symptoms, please seek emergency services immediately."""

        user_prompt = f"""[CLINICAL CONTEXT]
{context}

[PATIENT SYMPTOMS]
{symptoms}

Please validate the symptoms against the context and write the structured response:"""

        try:
            response = requests.post(
                f"{ollama_host}/api/generate",
                json={
                    "model": model_name,
                    "system": system_prompt,
                    "prompt": user_prompt,
                    "stream": False,
                    "options": {
                        "temperature": 0.2
                    }
                },
                timeout=45
            )
            
            if response.status_code == 200:
                return response.json().get("response", "").strip()
            else:
                return f"[WARNING] Ollama returned error {response.status_code}. Fallback diagnosis active.\n\n" + self._generate_fallback(symptoms, [])
        except Exception as e:
            print(f"Ollama API Connection Error: {e}")
            return f"[WARNING] Failed to connect to Ollama. Using fallback RAG response.\n\n" + self._generate_fallback(symptoms, [])

    def _generate_fallback(self, symptoms: str, documents: List[Dict]) -> str:
        """Synthesize advice locally from retrieved FAISS records if Ollama is unavailable."""
        if not documents:
            return """### Immediate First Aid:
- Rest immediately and stay in a comfortable, quiet room.
- Avoid self-medication until a doctor is consulted.

### Recommended Clinical Actions:
No matching clinical records could be found in the database. A doctor should perform a complete clinical evaluation.

### Lifestyle & Recovery Advice:
- Drink warm liquids (herbal teas, warm water).
- Keep hydrated and stay away from direct cold AC drafts.
- Monitor your temperature and symptoms.

### Medical Disclaimer:
This advice is a standard fallback recommendation. Consult a medical practitioner for diagnostic services."""

        # Synthesize from top retrieved document
        top_meta = documents[0]["metadata"]
        summary = top_meta["answer"]
        if len(summary) > 400:
            summary = summary[:400] + "..."

        return f"""### Immediate First Aid:
- Follow standard clinical rest and monitor symptoms closely.
- Keep the airway clear and stay hydrated.

### Recommended Clinical Actions:
Based on matching records (Source: {top_meta['source']}):
{summary}

### Lifestyle & Recovery Advice:
- Drink plenty of warm fluids (such as hot tea or broth) to soothe symptoms.
- Avoid direct exposure to cold air conditioning drafts.
- Ensure 8 hours of sleep and total body rest.

### Medical Disclaimer:
This is a synthesized fallback summary. Please seek professional medical attention for a formal prescription."""

    def _extract_diagnosis(self, response: str, retrieved_docs: List[Dict]) -> str:
        """Extract a short diagnostic phrase from the generated advice or retrieved documents."""
        # Check if we retrieved documents, use the closest question's disease or keyword
        if retrieved_docs:
            top_meta = retrieved_docs[0]["metadata"]
            # Look for common disease keywords in the patient question
            q = top_meta["question"].lower()
            if "cough" in q or "cold" in q:
                return "Upper Respiratory Infection / Common Cold"
            if "fever" in q:
                return "Febrile Illness / Fever"
            if "headache" in q or "migraine" in q:
                return "Cephalgia / Headache"
            
        # Parse from LLM output
        for line in response.split("\n"):
            if "summary:" in line.lower() or "first aid:" in line.lower():
                continue
            if line.startswith("-") or line.startswith("*"):
                # Clean up list bullet points
                clean = line.replace("-", "").replace("*", "").strip()
                if 10 < len(clean) < 60:
                    return clean
        return "General Symptom Assessment"

    def _calculate_confidence(self, documents: List[Dict]) -> float:
        """Calculate confidence percentage based on search similarity scores."""
        if not documents:
            return 50.0
        # Average similarity of retrieved results
        avg_score = np.mean([doc["score"] for doc in documents])
        return min(float(avg_score * 100), 98.0)

    def _assess_severity(self, symptoms: str, response: str) -> str:
        """Assess risk severity level."""
        symptoms_lower = (symptoms + " " + response).lower()
        critical_keywords = ["chest pain", "shortness of breath", "severe bleed", "unconscious", "cannot breathe", "emergency", "stroke"]
        high_keywords = ["high fever", "severe headache", "vomiting", "intense pain", "infection"]
        
        if any(kw in symptoms_lower for kw in critical_keywords):
            return "CRITICAL"
        elif any(kw in symptoms_lower for kw in high_keywords):
            return "HIGH"
        return "MODERATE"

    def _get_danger_color(self, symptoms: str, severity: str) -> str:
        """Return the hex color corresponding to risk level."""
        if severity == "CRITICAL":
            return "#FF0000"  # Red
        if severity == "HIGH":
            return "#FF6600"  # Orange
        return "#FFD700"  # Yellow

    def reset_conversation(self):
        """Reset history."""
        self.conversation_history = []
