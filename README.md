# 🏥 Clinical RAG Voice & Medical Consultation Assistant

A privacy-first **Clinical Retrieval-Augmented Generation (RAG)** system featuring both an interactive **Streamlit Voice & Text Consultation UI** and a production-ready **FastAPI REST API**.

It retrieves grounded clinical cases from a local **FAISS** vector database (`HealthCareMagic-100k` & `ChatDoctor-iCliniq`) using `all-MiniLM-L6-v2` embeddings, generates structured clinical guidance via local **Ollama** LLMs (`qwen2.5:0.5b`, `biomistral`, `meditron`), assesses symptom risk severity, and provides automatic offline fallback when an LLM server is unavailable.

---

## ✨ Key Features

* **Dual Interfaces:**
  * **Streamlit Voice & Text App (`apps/rag_streamlit_app.py`):** Three tabs — **Text Consultation**, **Voice Consultation** (microphone recording + speech-to-text + text-to-speech readout), and **Consultation Report History**.
  * **FastAPI REST API (`api_app.py`):** Headless endpoints `POST /api/consult` and `POST /diagnose` (for Hospital Management System integration) with interactive Swagger docs at `/docs` and health probes at `/health`.
* **Local Semantic RAG (`voice_chatbot/rag_agent.py`):** Prebuilt **1,500-case** FAISS `IndexFlatL2` vector database (`voice_chatbot/vector_kb_faiss/`) powered by `SentenceTransformer("all-MiniLM-L6-v2")`.
* **Local LLM Orchestration via Ollama:** Supports `qwen2.5:0.5b`, `biomistral`, and `meditron` with automatic model detection and deterministic RAG fallback if Ollama is offline.
* **Clinical Safety & Triage Guardrails:**
  * Structured 4-section output (*Immediate First Aid*, *Recommended Clinical Actions*, *Lifestyle & Recovery Advice*, *Medical Disclaimer*).
  * Automated risk severity classification (`CRITICAL` `#FF0000`, `HIGH` `#FF6600`, `MODERATE` `#FFD700`) and confidence scoring capped at `98.0%`.
  * Prompt-level suppression of patient demographics and personal identifiers.
* **LoRA / QLoRA Fine-Tuning Pipeline (`voice_chatbot/train_lora.py`):** Ready-to-run `PEFT` + `TRL SFTTrainer` workflow with optional 4-bit `NF4` quantization.
* **Dockerized Deployment (`docker-compose.yml`):** Multi-container setup spinning up the FastAPI backend, Ollama engine, and automatic model puller.

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    User([Patient / Clinician]) -->|Voice or Text| UI[Streamlit UI :8501\napps/rag_streamlit_app.py]
    Client([Web / Hospital Client]) -->|POST /api/consult| API[FastAPI Server :8000\napi_app.py]

    UI -->|Speech-to-Text / TTS| Speech[SpeechService\nvoice_chatbot/speech.py]
    UI --> Agent[RAGMedicalAgent\nvoice_chatbot/rag_agent.py]
    API --> Agent

    Agent -->|Encode & Search top-k=3| KB[MedicalKnowledgeBase\nall-MiniLM-L6-v2 + FAISS]
    KB <-->|Load index & metadata| FAISS[(vector_kb_faiss/\n1,500 Cases)]

    Agent -->|Context + System Prompt| Ollama[Ollama Server :11434\nqwen2.5:0.5b / biomistral / meditron]
    Ollama -->|Structured Clinical Advice| Agent
    Agent -.->|If Ollama offline / timeout| Fallback[Local RAG Fallback]
```

---

## 📁 Project Structure

```text
voice_chatbot/
├── api_app.py                      # FastAPI REST API server (port 8000)
├── apps/
│   └── rag_streamlit_app.py        # Streamlit Voice, Text & Report UI (port 8501)
├── voice_chatbot/
│   ├── __init__.py
│   ├── rag_agent.py                # MedicalKnowledgeBase (FAISS) & RAGMedicalAgent (Ollama)
│   ├── speech.py                   # PyAudio, SpeechRecognition (STT) & pyttsx3 (TTS)
│   ├── build_vector_kb.py          # Builds FAISS index from HealthCareMagic + iCliniq
│   ├── train_lora.py               # LoRA / 4-bit QLoRA fine-tuning with SFTTrainer
│   ├── dataset.csv                 # Auxiliary symptom-disease triage dataset
│   ├── vector_kb_faiss/
│   │   ├── index.faiss             # Prebuilt 1,500-case FAISS IndexFlatL2
│   │   └── documents.pkl           # Case metadata (question, answer, source)
│   └── results/lora_adapter/       # LoRA tokenizer & adapter config
├── run_training.py                 # CLI wrapper for train_lora.py
├── test_pipeline.py                # End-to-end CLI verification suite
├── PROJECT_REPORT.md               # Comprehensive technical & academic report (Markdown)
├── PROJECT_REPORT.docx             # Formatted Word report
├── DOCUMENTATION.md                # Additional architecture & math reference
├── DIAGRAMS_SOURCE.md              # Standalone Mermaid diagram sources
├── Dockerfile                      # API container image definition
├── docker-compose.yml              # FastAPI + Ollama + model puller stack
├── requirements.txt                # Python dependencies
└── .gitignore                      # Excludes .venv and >100 MB raw data/weights
```

> **Note on Large Files Excluded for GitHub:**
> GitHub enforces a **100 MB** per-file limit, so `.venv/`, `voice_chatbot/HealthCareMagic-100k.json` (143.85 MB), and `voice_chatbot/results/lora_adapter/model.safetensors` (1.98 GB) are excluded via `.gitignore`. The prebuilt `voice_chatbot/vector_kb_faiss/` index (**3.9 MB**) is included, so the chatbot works immediately after cloning.

---

## 🚀 Quick Start (Local Python + Ollama)

### 1. Prerequisites
* **Python 3.10 – 3.12**
* **[Ollama](https://ollama.com/)** installed and running on `http://localhost:11434`

Pull a local LLM in Ollama (lightweight fast option or specialized medical model):
```bash
# Fast lightweight model (~397 MB)
ollama pull qwen2.5:0.5b

# Optional larger clinical models
ollama pull biomistral
ollama pull meditron
```

### 2. Install Dependencies
```bash
git clone <your-repo-url>
cd voice_chatbot

python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 3. Run the Streamlit Voice & Text UI
```bash
streamlit run apps/rag_streamlit_app.py
```
Open **`http://localhost:8501`** in your browser.
* Select your installed Ollama model (`qwen2.5:0.5b`, `biomistral`, or `meditron`) in the sidebar.
* Use **Text Consultation**, **Voice Consultation**, or inspect past turns in **Report**.

### 4. Run the FastAPI REST Server
```bash
uvicorn api_app:app --host 127.0.0.1 --port 8000 --reload
```
* **Swagger UI:** `http://127.0.0.1:8000/docs`
* **Health Check:** `http://127.0.0.1:8000/health`

### 5. Run CLI Verification
```bash
# Full pipeline with Ollama:
python test_pipeline.py --query "I have a severe cold and high temperature" --model biomistral

# Offline local FAISS fallback only:
python test_pipeline.py --no_ollama
```

---

## 🐳 Docker Compose Deployment (API + Ollama)

Run the containerized FastAPI + Ollama stack with one command:
```bash
docker compose up --build
```
This boots `ollama` (`:11434`), automatically pulls `qwen2.5:0.5b` and `biomistral` into a persistent `ollama_data` volume, and starts `clinical-rag-api` on `:8000`.

---

## 📡 REST API Reference

### `GET /health`
Returns `{"success": true, "status": "healthy", "service": "Clinical RAG Agent API", "documents": 1500}`.

### `POST /api/consult` & `POST /diagnose`
**Request:**
```json
{
  "symptoms": "I have chest pain and shortness of breath",
  "model": "qwen2.5:0.5b"
}
```
*(The `model` field is optional; defaults to `OLLAMA_MODEL` env var or `biomistral`, falling back automatically to available Ollama models or local RAG.)*

**Response:**
```json
{
  "success": true,
  "status": "success",
  "symptoms": "I have chest pain and shortness of breath",
  "diagnosis": "Follow standard clinical rest and monitor symptoms closely.",
  "explanation": "### Immediate First Aid:\n...",
  "retrieved_sources": 3,
  "confidence": 61.47,
  "severity_level": "CRITICAL",
  "danger_color": "#FF0000",
  "latency_seconds": 0.02
}
```

---

## 🛠️ Rebuilding Knowledge Base & Fine-Tuning (Optional)

1. **Rebuild FAISS Index** (requires `voice_chatbot/HealthCareMagic-100k.json` locally and/or internet access for `lavita/ChatDoctor-iCliniq`):
   ```bash
   python voice_chatbot/build_vector_kb.py --hcm_limit 2000 --icliniq_limit 1000
   ```
2. **Fine-Tune with LoRA / QLoRA:**
   ```bash
   python run_training.py --model BioMistral/BioMistral-7B --subset 100 --epochs 1 --use_qlora
   ```

---

## 📄 Documentation & Reports
* Full Technical Report (Markdown): [`PROJECT_REPORT.md`](PROJECT_REPORT.md)
* Formatted Word Report: [`PROJECT_REPORT.docx`](PROJECT_REPORT.docx)

---

## ⚠️ Medical Disclaimer
This project is developed for academic and research demonstration purposes only. It is **not** a substitute for professional medical diagnosis, clinical judgment, or emergency care.
