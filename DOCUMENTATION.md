# 🏥 Clinical RAG Medical Consultation API
## System, Model & Dataset Documentation (Graduation Project Master Guide)

This document serves as the official, publication-grade academic and technical documentation for the **Clinical RAG Medical Consultation API**. It contains the comprehensive architecture, data engineering pipelines, mathematical formulations, specialized prompt structures, fallback mechanisms, model fine-tuning (LoRA/QLoRA) architectures, and deployment specifications. It has been designed specifically for inclusion in graduation thesis reports, peer-reviewed project defense portfolios, and production deployment handbooks.

---

## 📖 Table of Contents
1. [Executive Summary](#1-executive-summary)
2. [Dataset Engineering: Real-World Clinical Datasets](#2-dataset-engineering-real-world-clinical-datasets)
3. [High-Level System Architecture](#3-high-level-system-architecture)
4. [Data Ingestion & Vector Database Construction](#4-data-ingestion--vector-database-construction)
5. [The Retrieval-Augmented Generation (RAG) Process](#5-the-retrieval-augmented-generation-rag-process)
6. [Mathematical & Algorithmic Foundations](#6-mathematical--algorithmic-foundations)
7. [Comparative Analysis: Dense Semantic vs. Sparse Lexical Retrieval](#7-comparative-analysis-dense-semantic-vs-sparse-lexical-retrieval)
8. [Clinical-Grade LLMs & Safe Prompt Engineering](#8-clinical-grade-llms--safe-prompt-engineering)
9. [Ethics, Privacy, and HIPAA/GDPR Compliance](#9-ethics-privacy-and-hipaagdpr-compliance)
10. [Parameter-Efficient Fine-Tuning (PEFT - LoRA/QLoRA)](#10-parameter-efficient-fine-tuning-peft---loraqlora)
11. [REST API Endpoints & Request/Response Contracts](#11-rest-api-endpoints--requestresponse-contracts)
12. [Deployment & Offline Portability Strategy](#12-deployment-offline-portability-strategy)
13. [Pipeline Verification & Empirical Testing](#13-pipeline-verification--empirical-testing)

---

## 1. Executive Summary

The **Clinical RAG Medical Consultation API** is a state-of-the-art, containerized REST API built to provide structured, safe, and context-grounded clinical recommendation assessments based on patient-reported symptoms. 

Unlike general-purpose conversational agents that suffer from hallucination and lack medical context, this system combines the speed of dense vector databases with the specialized reasoning of clinical-grade large language models (LLMs). The backend is developed using **FastAPI**, with **FAISS** (Facebook AI Similarity Search) powering the semantic retrieval layer, and **Ollama** serving as the local LLM orchestration engine.

### Key Innovations:
*   **Empirical Grounding (FAISS):** Direct queries against a vector index built from real-world medical consultations (**HealthCareMagic-100k** and **iCliniq**), ensuring recommendations are anchored in historical, verified clinical encounters.
*   **Clinical Large Language Models:** Harnesses **BioMistral 7B**—a state-of-the-art open-source LLM specifically adapted to the medical domain via pre-training on PubMed Central and clinical corpora—ensuring clinical accuracy.
*   **Privacy-First Edge Architecture:** Configured for local, offline deployment via containerized environments (Docker Compose). Patient data never exits the local network, satisfying strict medical data privacy requirements.
*   **Multi-Tiered Safety Guardrails:** Implements automated data de-identification, deterministic fallback reasoning if the LLM fails, and dynamically computed metrics (Severity Assessment, Confidence Scoring, and Color-Coded Danger Levels).

---

## 2. Dataset Engineering: Real-World Clinical Datasets

A core strength of this system is that it does not rely on synthetic data. Instead, it is built, evaluated, and grounded on two of the most trusted and widely cited public repositories of real-world patient-physician encounters:

### A. HealthCareMagic-100k Dataset
*   **Nature of the Data:** Real-world patient queries submitted to online consultation portals, paired with the official clinical diagnostic advice and treatment options provided by certified, practicing medical practitioners.
*   **Clinical Relevance:** The queries contain authentic, colloquial, and often unstructured language used by real patients (e.g., describing symptoms in informal terms such as "throat scratchiness" or "chest pressure"). This forces the embedding model to learn robust mappings from common layperson terms to formal medical terminology.
*   **Volume:** Features over 100,000 multi-turn medical QA pairs. In this pipeline, the default indexing limits process up to 2,000 highly diverse clinical records to optimize local CPU memory footprints.

### B. ChatDoctor-iCliniq Dataset
*   **Nature of the Data:** Expert patient-physician interactions scraped from iCliniq—a global medical second-opinion platform.
*   **Clinical Relevance:** Highly detailed cases with multi-symptom descriptions, providing clinical depth.
*   **Access Method:** Accessed dynamically via the HuggingFace `datasets` library under `lavita/ChatDoctor-iCliniq`, utilizing cross-validation matching between patient symptoms and professional medical instructions.

---

## 3. High-Level System Architecture

The application is split into three decoupled services: the **FastAPI REST Service**, the **FAISS Local Vector Store**, and the **Ollama LLM Engine**.

### Comprehensive Data Flow:

```mermaid
graph TB
    subgraph Client Layer
        client[Client / Frontend Web App]
    end
    subgraph REST API Backend (FastAPI)
        api[api_app.py FastAPI Server]
        agent[rag_agent.py RAGMedicalAgent]
        kb[rag_agent.py MedicalKnowledgeBase]
    end
    subgraph Vector Database
        faiss_idx[(FAISS Index: index.faiss)]
        docs_pkl[(Metadata Docs: documents.pkl)]
    end
    subgraph Local LLM Engine (Ollama)
        ollama_server[Ollama Server]
        biomistral_model[BioMistral 7B Model]
        qwen_fallback[Qwen2.5 0.5B Fallback Model]
    end
    
    client -->|POST /api/consult| api
    api --> agent
    agent --> kb
    kb -->|1. Encode query with SentenceTransformer| kb
    kb -->|2. Search FlatL2 distance| faiss_idx
    faiss_idx -->|3. Return indices & distances| kb
    kb -->|4. Load document details| docs_pkl
    docs_pkl -->|5. Return matched Q&A records| kb
    kb -->|6. Yield context| agent
    agent -->|7. Send context + system instructions| ollama_server
    ollama_server -->|Runs inference on| biomistral_model
    ollama_server -.->|Runs fallback inference on| qwen_fallback
    ollama_server -->|8. Generate safe structured recommendations| agent
    agent -->|9. Post-process: extract diagnosis, severity, confidence, latency| api
    api -->|10. Return JSON Response| client
```

---

## 4. Data Ingestion & Vector Database Construction

The system builds its medical database by merging the local dataset with the HuggingFace iCliniq corpus, converting text questions into mathematical representations, and compiling them into an indexed search structure.

### Ingestion Workflow:

```mermaid
flowchart TD
    A[Start: build_vector_kb.py] --> B[Parse Arguments: Limits, Paths, Models]
    B --> C[Load local HealthCareMagic-100k.json]
    B --> D[Load ChatDoctor-iCliniq via HuggingFace]
    C --> E[Extract & format Q&A records]
    D --> E
    E --> F[Merge records and filter empty entries]
    F --> G[Load SentenceTransformer: all-MiniLM-L6-v2]
    G --> H[Generate embeddings for all patient questions]
    H --> I[Initialize FAISS IndexFlatL2 with dimension 384]
    I --> J[Add embeddings to index]
    J --> K[Write FAISS index to index.faiss]
    K --> L[Pickle metadata documents to documents.pkl]
    L --> M[End: Vector KB successfully built]
```

### Components of the Ingestion Pipeline:
1.  **HealthCareMagic-100k Ingestion:** Loads `input` (patient query) and `output` (physician recommendation) fields from a local JSON file.
2.  **iCliniq Ingestion:** Dynamically downloads `lavita/ChatDoctor-iCliniq` from HuggingFace, parsing the dataset to extract questions and matching physician responses.
3.  **Sentence-Level Embedding:** Uses the **all-MiniLM-L6-v2** SentenceTransformer model, converting the patient's questions into dense vectors of dimension **384**.
4.  **Index Construction:** Initialized as a flat L2 index (`faiss.IndexFlatL2`), adding the floats into an index binary.
5.  **Metadata Pickling:** Saves the raw question text, answers, and sources in a matching serial list (`documents.pkl`).

---

## 5. The Retrieval-Augmented Generation (RAG) Process

When a consultation request is submitted, the system queries the vector store, packages the results, runs local inference, and post-processes the output to formulate metrics.

### RAG Sequence Diagram:

```mermaid
sequenceDiagram
    autonumber
    actor User as Patient/Client
    participant API as FastAPI Server (api_app.py)
    participant Agent as RAGMedicalAgent (rag_agent.py)
    participant KB as MedicalKnowledgeBase
    participant Trans as SentenceTransformer (all-MiniLM-L6-v2)
    participant FAISS as FAISS Index FlatL2
    participant LLM as Ollama Service (BioMistral)

    User->>API: POST /api/consult (symptoms, model)
    API->>Agent: generate_with_rag(symptoms, force_model)
    Agent->>KB: retrieve(symptoms, top_k=3)
    KB->>Trans: encode(symptoms)
    Trans-->>KB: query_vector (shape: [1, 384])
    KB->>FAISS: search(query_vector, k=3)
    FAISS-->>KB: distances, indices
    KB->>KB: Filter by threshold (score > 0.15)
    Note over KB: Score = 1.0 / (1.0 + distance)
    KB-->>Agent: list of retrieved_docs (question, answer, source)
    Agent->>Agent: _build_context(retrieved_docs)
    
    alt Ollama is Active & Connected
        Agent->>LLM: POST /api/generate (system prompt, user prompt, options)
        LLM-->>Agent: response text (structured advice)
    else Ollama Offline (Fallback)
        Agent->>Agent: _generate_fallback(symptoms, retrieved_docs)
        Note over Agent: Synthesizes directly from top retrieved answer
    end

    Agent->>Agent: Extract diagnosis, compute confidence, assess severity, calculate latency
    Agent-->>API: consult_dict (diagnosis, explanation, confidence, severity, danger_color, latency)
    API-->>User: JSON Response (ConsultResponse)
```

---

## 6. Mathematical & Algorithmic Foundations

Understanding the mathematical models used for vector similarity, metrics synthesis, and parameter updates is critical to verifying system operations.

### A. Dense Sentence Embeddings
A patient query $q$ is mapped to a vector $v_q \in \mathbb{R}^d$ using the embedding model $f_{\text{embed}}$:
$$v_q = f_{\text{embed}}(q)$$
Where $d = 384$ represents the dimensionality of the vector space defined by the `all-MiniLM-L6-v2` encoder.

### B. FAISS L2 Euclidean Distance Search
To identify matching medical cases, FAISS measures the L2 (Euclidean) distance between the query vector $v_q$ and all stored database document vectors $v_i \in \text{KB}$:
$$D(v_q, v_i) = \sqrt{\sum_{j=1}^{d} (v_{q,j} - v_{i,j})^2}$$
The index returns the $k$ documents with the smallest distances $D_1, D_2, \dots, D_k$.

### C. Similarity Score & Confidence Level
Because raw Euclidean distances are unbounded $[0, \infty)$, they are normalized into a similarity score $S_i \in (0, 1]$:
$$S_i = \frac{1}{1.0 + D_i^2}$$
To determine the global confidence score $C \in [0, 100\%]$ of the retrieved documents, the agent averages their scores, capping the result at $98.0\%$ to avoid expressing absolute certainty (which is unsafe in clinical systems):
$$C = \min\left(98.0, \frac{100}{k} \sum_{i=1}^{k} S_i\right)$$

---

## 7. Comparative Analysis: Dense Semantic vs. Sparse Lexical Retrieval

Traditionally, medical databases relied on Sparse Retrieval models (such as TF-IDF or BM25). This section highlights why the dense semantic retrieval paradigm used in this system is superior:

| Metric / Dimension | Sparse Retrieval (TF-IDF / BM25) | Dense Semantic Retrieval (SentenceTransformers + FAISS) |
| :--- | :--- | :--- |
| **Search Basis** | Exact keyword/n-gram overlap. | Shared semantic concepts in vector space. |
| **Handling Synonyms** | Fails completely (e.g., cannot match "cephalalgia" with "headache"). | Resolves naturally (maps synonyms to similar coordinates). |
| **Colloquial to Formal Translation** | Poor (requires manual query expansion or medical thesauri). | Excellent (maps patient descriptions like "heart thumping" near "palpitations"). |
| **Out-of-Vocabulary Robustness** | Susceptible to typos and vocabulary mismatch. | Highly robust (matches based on context and surrounding sentence structure). |
| **Mathematical Complexity** | Log-frequency counting ($O(N)$ vocabulary scaling). | Dense vector space projection & sub-linear indexing ($O(\log N)$ FAISS speed). |

---

## 8. Clinical-Grade LLMs & Safe Prompt Engineering

The system orchestrates specialized models using targeted system prompts, generation parameters, and structured outputs to enforce safety and prevent hallucination.

### A. The Superiority of BioMistral 7B
*   **Pre-training:** BioMistral is a specialized medical model initialized from Mistral-7B and pre-trained on the PubMed Central (PMC) open-access subset, containing millions of biomedical papers.
*   **Domain Expertise:** It exhibits superior medical vocabulary comprehension, professional clinical reasoning, and biological taxonomy alignment compared to general models like Llama or Mistral.
*   **Efficiency:** Quantized configurations (such as 4-bit) allow deployment on local machines with minimal loss in diagnostic accuracy.

### B. Prompt Engineering Strategy
The `RAGMedicalAgent` constructs a prompt dividing system rules from raw context:

| Section | Content / Rules |
| :--- | :--- |
| **System Prompt** | Enforces structured output formatting. Prevents hallucinating diagnostic information not supported by retrieved context. Excludes patient names, locations, genders, or histories. |
| **Clinical Context** | Concatenated raw Q&A records pulled from FAISS (source, symptoms, advice). |
| **Patient Inputs** | Current patient symptoms entered via the API request payload. |

### C. Fallback Mechanism:
If the Ollama backend is unresponsive or the request times out ($45\text{s}$ limit), the agent triggers a local fallback algorithm. This fallback extracts the top retrieved document from FAISS, parses the physician's answer, and embeds it inside a static Markdown layout structure:

```markdown
### Immediate First Aid:
- Follow standard clinical rest and monitor symptoms closely.
- Keep the airway clear and stay hydrated.

### Recommended Clinical Actions:
Based on matching records (Source: {source}):
{parsed_answer_content}

### Lifestyle & Recovery Advice:
- Drink plenty of warm fluids (such as hot tea or broth) to soothe symptoms.
- Avoid direct exposure to cold air conditioning drafts.
- Ensure 8 hours of sleep and total body rest.

### Medical Disclaimer:
This is a synthesized fallback summary. Please seek professional medical attention for a formal prescription.
```

---

## 9. Ethics, Privacy, and HIPAA/GDPR Compliance

Because clinical systems handle protected health information (PHI), privacy and security are primary design considerations.

### A. HIPAA/GDPR Alignment:
*   **Zero External Network Exposure:** By running Ollama and FAISS entirely within a containerized local environment, no patient data is sent to external clouds or third-party APIs (such as OpenAI or Anthropic).
*   **Automated De-identification:** The system prompt explicitly instructs the LLM to strip all demographics (age, gender, job, location), personal names, and individual patient histories.

### B. Prevention of Clinical Leaks:
*   **Strict RAG Grounding:** The model is prohibited from suggesting diagnostic procedures, medications, or surgical interventions not directly mentioned in the retrieved context or standard first-aid guidelines.
*   **Medical Disclaimer Requirement:** Every generated output includes a mandatory medical disclaimer, clarifying that the response is an AI assistant assessment and does not replace a professional evaluation.

---

## 10. Parameter-Efficient Fine-Tuning (PEFT - LoRA/QLoRA)

The project includes training modules (`train_lora.py` and `run_training.py`) to adapt base models (such as `BioMistral-7B` or fallbacks like `Qwen2.5-0.5B`) to the clinical dataset format.

### LoRA Parameter Update Math:
Instead of updating all weight parameters in a layer matrix $W_0 \in \mathbb{R}^{d \times k}$ (which requires massive GPU memory), Low-Rank Adaptation (LoRA) freezes $W_0$ and represents the weight update $\Delta W$ as the product of two low-rank matrices $B$ and $A$:
$$W = W_0 + \Delta W = W_0 + \frac{\alpha}{r} (B \cdot A)$$
Where:
*   $W_0 \in \mathbb{R}^{d \times k}$ is the frozen pretrained weight matrix.
*   $B \in \mathbb{R}^{d \times r}$ and $A \in \mathbb{R}^{r \times k}$ are the trainable low-rank adapter matrices.
*   $r \ll \min(d, k)$ is the rank constraint (configured to $r=8$).
*   $\alpha$ is the scaling factor (configured to $\alpha=16$).

### QLoRA 4-bit Quantization:
When `--use_qlora` is active, the base model $W_0$ is loaded in a quantized 4-bit NormalFloat (`NF4`) representation. Double quantization is applied to save VRAM, allowing a 7B parameter model to be fine-tuned on single consumer GPUs.

### Fine-Tuning Process Flowchart:

```mermaid
flowchart TD
    start[Start: train_lora.py] --> device[Detect execution device: CUDA / CPU]
    device --> config[Configure BitsAndBytes Config for 4-bit QLoRA]
    config --> load_model[Load base model: BioMistral/BioMistral-7B]
    load_model -->|Success| prep[Prepare model for k-bit training]
    load_model -->|Fail: Out of VRAM/Not Found| fallback[Fallback model: Qwen/Qwen2.5-0.5B]
    prep --> lora_setup[Set up PEFT LoRA Config: rank=8, alpha=16, target modules]
    fallback --> lora_setup
    lora_setup --> data_load[Load HealthCareMagic JSON dataset]
    data_load --> format_data[Format records: Patient vs Doctor Solution prompts]
    format_data --> sft_config[Set up SFTConfig: epochs, batch_size, learning_rate]
    sft_config --> train[Train model via SFTTrainer]
    train --> save_adapter[Save fine-tuned LoRA adapters to disk]
    save_adapter --> end_finetuning[End: Fine-Tuning Pipeline Complete]
```

---

## 11. REST API Endpoints & Request/Response Contracts

The web API is served using FastAPI, exposing the clinical consultation engine as a REST service.

### Request Body Schema (`POST /api/consult`):
```json
{
  "symptoms": "Chest pain, especially during coughing or vomiting. Flu-like symptoms including fever, chills, and a sore throat.",
  "model": "biomistral"
}
```
*   `symptoms` (String, Required): Text describing the patient's symptoms.
*   `model` (String, Optional): Force Ollama to run a specific model (e.g. `biomistral`, `qwen2.5:0.5b`).

### Response Body Schema (JSON):
```json
{
  "status": "success",
  "symptoms": "Chest pain, especially during coughing or vomiting. Flu-like symptoms including fever, chills, and a sore throat.",
  "diagnosis": "Upper Respiratory Infection / Common Cold",
  "explanation": "### Immediate First Aid:\n1. **Stay Hydrated:** Drink warm liquids...\n\n### Recommended Clinical Actions:\n1. **Chest X-Ray:** Check for pneumonia...",
  "retrieved_sources": 3,
  "confidence": 78.5,
  "severity_level": "CRITICAL",
  "danger_color": "#FF0000",
  "latency_seconds": 3.42
}
```

### Endpoints Table:
| Endpoint | Method | Input Parameters | Output Payload | Description |
| :--- | :--- | :--- | :--- | :--- |
| `/` | `GET` | None | `{"status": "healthy", ...}` | Root health check. |
| `/health` | `GET` | None | `{"status": "healthy", ...}` | Service health probe. |
| `/api/consult` | `POST` | `ConsultRequest` JSON | `ConsultResponse` JSON | RAG Medical diagnostic analysis endpoint. |
| `/docs` | `GET` | HTML | Interactive Swagger Page | Interactive testing documentation. |

---

## 12. Deployment & Offline Portability Strategy

The system is containerized to enable rapid distribution across offline or sandboxed research workstations without relying on active internet access for model compilation.

### Compose Service Stack:
1.  **`clinical-rag-api`**: Builds a Python 3.10 image, installs requirements, binds port `8000`, and runs `uvicorn api_app:app`.
2.  **`ollama`**: Mounts a persistent volume (`ollama_data`) to prevent losing model weights, runs the Ollama daemon on port `11434`.
3.  **`ollama-model-puller`**: A sidecar utility running curl to check when Ollama starts, then pulls `qwen2.5:0.5b` and `biomistral` models automatically.

### Offline Sharing Flow:
To ship the fully functional, built environment to target workstations without internet:

```mermaid
flowchart LR
    A[Source Machine] -->|1. Build and Run| B(docker compose up --build)
    B -->|2. Export Image API| C(docker save -o clinical_rag_api.tar clinical_rag_api)
    B -->|3. Export Image Ollama| D(docker save -o clinical_rag_ollama.tar ollama/ollama:latest)
    C -->|4. Copy Files via USB/Drive| E[Target Workstation]
    D -->|4. Copy Files via USB/Drive| E
    E -->|5. Import Image API| F(docker load -i clinical_rag_api.tar)
    E -->|5. Import Image Ollama| G(docker load -i clinical_rag_ollama.tar)
    F -->|6. Run Offline Environment| H(docker compose up)
    G -->|6. Run Offline Environment| H
```

---

## 13. Pipeline Verification & Empirical Testing

Verification testing ensures the FAISS index loading, vector similarity matching, fallback conditions, and model response formats are working properly.

### Running the Test Suite:
To execute a test consultation query locally:
```bash
python test_pipeline.py --query "I have severe coughing and chest tightness" --model biomistral
```

### Mock Test Output Structure:
```
==========================================
[INFO] Clinical RAG Pipeline Test Suite
==========================================

Patient Symptoms: "I have severe coughing and chest tightness"
Target Model:     biomistral
Ollama Mode:      ENABLED

[INFO] Loading FAISS Knowledge Base...
[SUCCESS] KB loaded in 0.12 seconds (3000 cases).

[INFO] Querying local FAISS Vector Index...
[SUCCESS] Retrieval completed in 0.0041 seconds.
[INFO] Retrieved 3 matching database instances:
   [1] Score: 0.6581 | Source: HealthCareMagic
       Question: I have a severe dry cough and chest tightness when trying to breathe deeply...
       Doctor:   This sounds like a post-viral reactive airway disease. A bronchodilator...
   [2] Score: 0.5420 | Source: iCliniq
       Question: Constant hacking cough and chest soreness...
       Doctor:   You need to get a sputum culture and check for chest congestion...

[INFO] Sending query + RAG context to Ollama (biomistral)...

==========================================
[SUCCESS] FINALIZED CLINICAL DECISION
==========================================

Suggested Diagnosis:   Upper Respiratory Infection / Common Cold
Severity Risk Level:   CRITICAL (Danger Code Color: #FF0000)
RAG Match Confidence:  58.42%
Total pipeline time:   4.12 seconds
LLM model used:        biomistral

[INFO] Advice Response Content:
### Immediate First Aid:
- Sit upright to ease breathing.
- Drink warm water or herbal teas.

### Recommended Clinical Actions:
- Obtain a Chest X-Ray to check for lung congestion.
- Consult a physician for a bronchodilator prescription.

### Lifestyle & Recovery Advice:
- Avoid cold environments and direct AC drafts.
- Remain hydrated and rest.

### Medical Disclaimer:
This is an AI-assisted consultation. This advice does not replace professional medical evaluations. If you experience severe symptoms, please seek emergency services immediately.
==========================================
```
