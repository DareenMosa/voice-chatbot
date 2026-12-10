# 🏥 Clinical RAG Voice & Medical Consultation System
## Comprehensive Technical & Project Report

---

## Table of Contents
1. [Executive Summary](#1-executive-summary)
2. [Problem Statement & Design Objectives](#2-problem-statement--design-objectives)
3. [System Architecture & Interfaces](#3-system-architecture--interfaces)
4. [Dataset Engineering & FAISS Knowledge Base](#4-dataset-engineering--faiss-knowledge-base)
5. [Mathematical Formulation of Semantic Retrieval & Scoring](#5-mathematical-formulation-of-semantic-retrieval--scoring)
6. [Voice Interaction Pipeline (STT & TTS)](#6-voice-interaction-pipeline-stt--tts)
7. [Clinical LLM Orchestration, Prompting & Fallback Mechanism](#7-clinical-llm-orchestration-prompting--fallback-mechanism)
8. [Severity Triage & Clinical Safety Guardrails](#8-severity-triage--clinical-safety-guardrails)
9. [Parameter-Efficient Fine-Tuning (LoRA / QLoRA)](#9-parameter-efficient-fine-tuning-lora--qlora)
10. [Deployment Architecture (Local & Docker Compose)](#10-deployment-architecture-local--docker-compose)
11. [Empirical Verification & Observed Test Results](#11-empirical-verification--observed-test-results)
12. [Repository Structure & GitHub Readiness](#12-repository-structure--github-readiness)

---

## 1. Executive Summary

The **Clinical RAG Voice & Medical Consultation System** is a local-first clinical decision-support and triage assistant built for graduation-project medical AI workflows. Rather than relying solely on unconstrained generative language models—which are prone to clinical hallucinations and privacy leaks—the system combines **dense semantic retrieval (FAISS + SentenceTransformers)** over real physician-patient Q&A encounters with **local Large Language Models served via Ollama** (`qwen2.5:0.5b`, `biomistral`, `meditron`), deterministic offline fallback synthesis, automated symptom risk classification, and dual user interfaces:

1. **Interactive Voice & Text Web UI (`apps/rag_streamlit_app.py`)** built with Streamlit, featuring text consultation, microphone voice consultation (`SpeechRecognition` + `pyttsx3`), and session consultation reporting.
2. **Headless REST API (`api_app.py`)** built with FastAPI, exposing `/health`, `POST /api/consult`, and `POST /diagnose` for integration with external web or hospital management dashboards.

All inference, vector search, and text-to-speech synthesis execute locally, eliminating third-party LLM cloud exposure for patient symptom descriptions.

---

## 2. Problem Statement & Design Objectives

General-purpose chatbots exhibit four major failure modes in clinical settings:
* **Hallucinated Treatments:** Generating plausible-sounding but unverified medical instructions without case grounding.
* **Data Privacy Exposure:** Sending sensitive patient symptom narratives to external commercial APIs.
* **Unstructured Output:** Producing verbose prose instead of actionable triage guidance.
* **Single Point of Failure:** Crashing completely when a heavy LLM backend is offline or times out.

To address these challenges, the system was engineered around five core objectives:
1. **Grounded Retrieval:** Anchor every response to top-$k$ real clinical Q&A records indexed in FAISS (`1,500` cases).
2. **Modular Local LLMs:** Support multiple Ollama models (`qwen2.5:0.5b` for fast CPU/edge execution; `biomistral` / `meditron` for specialized clinical generation).
3. **Graceful Degradation:** Fall back automatically to structured FAISS synthesis if Ollama is unreachable or exceeds the `45s` request timeout.
4. **Multimodal Accessibility:** Support both typed symptom entry and spoken voice input/output.
5. **Portability:** Run identically via local Python `.venv`, Docker Compose, or standalone REST clients.

---

## 3. System Architecture & Interfaces

The codebase decouples presentation layers (`apps/rag_streamlit_app.py` and `api_app.py`) from the core RAG engine (`voice_chatbot/rag_agent.py`) and audio layer (`voice_chatbot/speech.py`).

```mermaid
flowchart TB
    subgraph Presentation["Presentation & Client Layer"]
        ST["Streamlit UI (:8501)<br/>apps/rag_streamlit_app.py<br/>(Text | Voice | Report Tabs)"]
        API["FastAPI Server (:8000)<br/>api_app.py<br/>(GET /health | POST /api/consult | POST /diagnose)"]
    end

    subgraph Audio["Voice Processing Layer"]
        STT["SpeechRecognition<br/>(Google Audio Transcription)"]
        TTS["pyttsx3 + PyAudio<br/>(Local Offline TTS & Mic Stream)"]
    end

    subgraph Core["Core Clinical RAG Engine (voice_chatbot/rag_agent.py)"]
        AGENT["RAGMedicalAgent<br/>- Context Builder<br/>- Prompt Guardrails<br/>- Severity & Confidence Scorer<br/>- Deterministic Fallback"]
        KB["MedicalKnowledgeBase<br/>- all-MiniLM-L6-v2 Encoder<br/>- FAISS IndexFlatL2 Search"]
    end

    subgraph Storage["Local Knowledge & Weights"]
        FAISS[("vector_kb_faiss/<br/>index.faiss (2.30 MB)<br/>documents.pkl (1.60 MB)")]
        LORA[("results/lora_adapter/<br/>PEFT LoRA Weights & Tokenizer")]
    end

    subgraph LLM["Local Inference Service"]
        OLLAMA["Ollama Daemon (:11434)<br/>qwen2.5:0.5b | biomistral | meditron"]
    end

    ST <--> Audio
    ST --> AGENT
    API --> AGENT
    AGENT --> KB
    KB <--> FAISS
    AGENT -->|HTTP /api/generate| OLLAMA
    LORA -.->|Fine-Tuned Adapter Artifacts| OLLAMA
```

### Interface Comparison

| Component | Entry Point | Port | Primary Use Case |
| :--- | :--- | :--- | :--- |
| **Streamlit Voice & Text UI** | `apps/rag_streamlit_app.py` | `8501` | Direct patient/clinician interaction with Text, Voice (`st.audio_input`), and Report tabs |
| **FastAPI REST Service** | `api_app.py` | `8000` | Programmatic JSON integration (`POST /api/consult`, `POST /diagnose`) and Swagger testing (`/docs`) |
| **CLI Test Harness** | `test_pipeline.py` | CLI | Automated retrieval, latency, and fallback verification |

---

## 4. Dataset Engineering & FAISS Knowledge Base

### 4.1 Clinical Data Sources
The knowledge base builder (`voice_chatbot/build_vector_kb.py`) merges two real-world medical consultation corpora alongside an auxiliary triage CSV:

1. **HealthCareMagic-100k (`voice_chatbot/HealthCareMagic-100k.json`, 143.85 MB):**
   * Real patient symptom descriptions (`input`) paired with physician recommendations (`output`).
   * Captures informal, layperson symptom phrasing (e.g., *"throat scratchiness"*, *"chest tightness"*).
2. **ChatDoctor-iCliniq (`lavita/ChatDoctor-iCliniq` via HuggingFace `datasets`):**
   * Detailed second-opinion medical Q&A encounters (`input` paired with `answer_icliniq` / `answer_chatdoctor` / `output`).
3. **Auxiliary Triage Dataset (`voice_chatbot/dataset.csv`, 0.25 MB):**
   * Structured symptom-to-disease reference dataset retained for classical classification experiments.

### 4.2 Prebuilt Vector Index (`voice_chatbot/vector_kb_faiss/`)
Running `build_vector_kb.py` encodes each patient question into a dense 384-dimensional vector using `SentenceTransformer("all-MiniLM-L6-v2")` and stores:
* **`index.faiss` (2.30 MB):** `faiss.IndexFlatL2` exact Euclidean vector index.
* **`documents.pkl` (1.60 MB):** Pickled list of **1,500** verified clinical Q&A dictionaries (`question`, `answer`, `source`), combining records from both **iCliniq** and **HealthCareMagic**.

Because the compiled index is only **3.90 MB**, it is committed directly to the repository so retrieval works immediately without re-downloading or re-indexing the 143.85 MB raw JSON file.

---

## 5. Mathematical Formulation of Semantic Retrieval & Scoring

### 5.1 Dense Vector Embedding
Given an input symptom query $q$, `MedicalKnowledgeBase.retrieve()` maps the text to a 384-dimensional floating-point vector (`float32`):
$$\mathbf{v}_q = f_{\text{MiniLM}}(q) \in \mathbb{R}^{384}$$

### 5.2 FAISS L2 Search & Similarity Normalization
FAISS `IndexFlatL2` computes the squared L2 distance $d_i = \|\mathbf{v}_q - \mathbf{v}_i\|_2^2$ between $\mathbf{v}_q$ and every indexed patient query vector $\mathbf{v}_i$, returning the top $k=3$ nearest neighbors.

In `rag_agent.py`, each raw FAISS distance $d_i$ is converted into a bounded similarity score $S_i \in (0, 1]$:
$$S_i = \frac{1.0}{1.0 + d_i}$$

Only matches exceeding the relevance threshold **$S_i > 0.15$** are retained as RAG context.

### 5.3 Confidence Ceiling
To prevent unsafe overconfidence in clinical recommendations, `RAGMedicalAgent._calculate_confidence()` computes the mean similarity of retained matches scaled to a percentage and hard-capped at **$98.0\%$** (defaulting to **$50.0\%$** when no records pass the threshold):
$$C = \min\left(100 \times \frac{1}{m}\sum_{i=1}^{m} S_i,\; 98.0\right)$$

---

## 6. Voice Interaction Pipeline (STT & TTS)

Voice capabilities are implemented in `voice_chatbot/speech.py` (`SpeechService`) and integrated into Tab 2 (`Voice Consultation`) of `apps/rag_streamlit_app.py`:

* **Audio Capture:**
  * In Streamlit: `st.audio_input("Microphone Input")` captures browser audio directly into an audio buffer.
  * In `SpeechService`: `pyaudio.PyAudio` records mono `paInt16` streams at `44,100 Hz` (`frames_per_buffer=1024`) into temporary `.wav` files, alongside a blocking `listen()` helper (`timeout=5`, `phrase_time_limit=15`).
* **Speech-to-Text (STT):** `speech_recognition.Recognizer().recognize_google(audio_data)` transcribes patient speech into natural-language symptom text, which is passed directly into `RAGMedicalAgent.generate_with_rag()`.
* **Text-to-Speech (TTS):** `pyttsx3` speaks the extracted diagnosis summary locally offline (`SpeechService().speak(result["diagnosis"])`), wrapped in defensive error handling so audio device issues never crash consultation output.

---

## 7. Clinical LLM Orchestration, Prompting & Fallback Mechanism

### 7.1 Ollama Integration & Model Resolution
`RAGMedicalAgent._init_ollama()` connects to `OLLAMA_HOST` (default `http://localhost:11434`) via `/api/tags`:
1. Fetches installed local models (`self.available_models`).
2. Performs substring matching so base names (e.g., `biomistral`) resolve to tagged models (e.g., `biomistral:latest`).
3. If the requested model is not pulled locally, automatically falls back to the first available Ollama model (for example, `qwen2.5:0.5b`).
4. In `apps/rag_streamlit_app.py`, the sidebar tracks `requested_model` and `requested_use_ollama` in `st.session_state` so model resolution does not clear `conversation_history` across Streamlit reruns.

### 7.2 Safe Prompt Structure
Queries to `/api/generate` use low-temperature decoding (`temperature=0.2`, `timeout=45s`) with a strict system prompt enforcing:
* Grounding exclusively in the retrieved `[CLINICAL CONTEXT]` records and standard safety first aid.
* Zero hallucinated treatments when context does not match.
* Complete omission of patient demographics or PII (age, gender, occupation, personal case history).
* Exact 4-section Markdown formatting:
  1. `### Immediate First Aid:`
  2. `### Recommended Clinical Actions:`
  3. `### Lifestyle & Recovery Advice:`
  4. `### Medical Disclaimer:`

### 7.3 Deterministic Local Fallback
If Ollama is unreachable, returns a non-200 status, or times out, `RAGMedicalAgent._generate_fallback()` activates seamlessly:
* When matching FAISS documents exist, it synthesizes the top retrieved physician response (truncated safely at `400` characters) into the same 4-section clinical template with source attribution.
* When no documents pass the `0.15` threshold, it returns safe general rest, hydration, monitoring, and physician-consultation guidance.

---

## 8. Severity Triage & Clinical Safety Guardrails

`RAGMedicalAgent` evaluates combined symptom and advice text via `_assess_severity()` and maps each tier to a hex danger indicator via `_get_danger_color()`:

| Severity Level | Hex Color | Trigger Keywords |
| :--- | :--- | :--- |
| **CRITICAL** | `#FF0000` (Red) | `chest pain`, `shortness of breath`, `severe bleed`, `unconscious`, `cannot breathe`, `emergency`, `stroke` |
| **HIGH** | `#FF6600` (Orange) | `high fever`, `severe headache`, `vomiting`, `intense pain`, `infection` |
| **MODERATE** | `#FFD700` (Yellow) | Default baseline when no critical or high-risk keywords match |

Additional safety mechanisms include empty-input rejection (`HTTP 400` in FastAPI; error status in `RAGMedicalAgent`), confidence capping at `98.0%`, and a mandatory medical disclaimer on every response.

---

## 9. Parameter-Efficient Fine-Tuning (LoRA / QLoRA)

The repository provides an end-to-end supervised fine-tuning workflow via `run_training.py` and `voice_chatbot/train_lora.py`:

* **Base Model & Fallback:** Defaults to `BioMistral/BioMistral-7B`, automatically falling back to `Qwen/Qwen2.5-0.5B` if the 7B model cannot be loaded on local hardware.
* **4-bit QLoRA (`--use_qlora`):** Configures `BitsAndBytesConfig` with `load_in_4bit=True`, `bnb_4bit_quant_type="nf4"`, `torch.float16` compute dtype, and double quantization.
* **LoRA Adapter Configuration:**
  * Rank $r = 8$, scaling factor $\alpha = 16$, dropout $= 0.05$, `bias="none"`, `task_type="CAUSAL_LM"`.
  * Target attention projections: `["q_proj", "v_proj", "k_proj", "o_proj"]`.
* **Training Loop:** Uses `trl.SFTTrainer` (`max_length=512`, `gradient_accumulation_steps=4`, `learning_rate=2e-4`) formatted over `Patient: ... \nDoctor Solution: ...` pairs from `HealthCareMagic-100k.json`, saving adapter weights and tokenizer artifacts to `voice_chatbot/results/lora_adapter/`.

---

## 10. Deployment Architecture (Local & Docker Compose)

### 10.1 Local Python Development
* Isolated `.venv` environment with FastAPI, Uvicorn, FAISS (`faiss-cpu`), SentenceTransformers, PyTorch, Transformers, PEFT, TRL, Streamlit, SpeechRecognition, pyttsx3, and PyAudio.
* Streamlit UI runs on port `8501`; FastAPI REST API runs on port `8000`.

### 10.2 Containerized Deployment (`Dockerfile` & `docker-compose.yml`)
`docker-compose.yml` defines three coordinated services:
1. **`clinical-rag-api`:** Python 3.10-slim image installing `requirements.txt` (with `build-essential`, `curl`, and `portaudio19-dev`), exposing port `8000`, and configured with `OLLAMA_HOST=http://ollama:11434` and `OLLAMA_MODEL=biomistral`.
2. **`ollama`:** Official `ollama/ollama:latest` container on port `11434` backed by persistent Docker volume `ollama_data`.
3. **`ollama-model-puller`:** Sidecar container automatically pulling `qwen2.5:0.5b` and `biomistral` into the shared Ollama volume on startup.

---

## 11. Empirical Verification & Observed Test Results

All core components were verified in the standalone `E:\study\voice_chatbot` workspace:

### 11.1 CLI Pipeline Verification (`test_pipeline.py --no_ollama`)
* **Knowledge Base Loaded:** `1,500` documents from `voice_chatbot/vector_kb_faiss/index.faiss`.
* **Test Query:** `"I have a severe cold and high temperature"`
* **Top-3 FAISS Similarity Scores:**
  1. `0.5757` (Source: `iCliniq`)
  2. `0.5650` (Source: `iCliniq`)
  3. `0.5394` (Source: `HealthCareMagic`)
* **Pipeline Output:**
  * Suggested Diagnosis: `Upper Respiratory Infection / Common Cold`
  * Severity Risk Level: `MODERATE` (`#FFD700`)
  * RAG Match Confidence: `56.00%`
  * Exit Status: `0` (clean execution)

### 11.2 FastAPI Endpoint Verification (`api_app.py`)
* `GET /health` → `200 OK`: `{"success": true, "status": "healthy", "service": "Clinical RAG Agent API", "documents": 1500}`
* `POST /api/consult` (`{"symptoms": "I have chest pain and shortness of breath"}`) → `200 OK`:
  * Retrieved Sources: `3`
  * RAG Match Confidence: `61.47%`
  * Severity Level: `CRITICAL` (`#FF0000`)

### 11.3 Streamlit Server & Local Ollama Verification
* `apps/rag_streamlit_app.py` booted cleanly on `http://localhost:8501` and returned `200 OK`.
* Local Ollama daemon verified active on `127.0.0.1:11434` with `qwen2.5:0.5b` (`397 MB`) installed.
* All Python entry points passed `py_compile` syntax validation.

---

## 12. Repository Structure & GitHub Readiness

To ensure smooth GitHub hosting within GitHub's **100 MB per-file limit**, `.gitignore` excludes local virtual environments (`.venv/`), caches (`__pycache__/`), raw `HealthCareMagic-100k.json` (`143.85 MB`), and `model.safetensors` (`1.98 GB`), while retaining the compact prebuilt FAISS index (`index.faiss` + `documents.pkl`, `3.90 MB` total) so anyone cloning the repository can run both the Streamlit Voice UI and FastAPI server immediately.
