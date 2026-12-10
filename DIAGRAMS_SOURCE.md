# 📊 Mermaid Diagrams Source Code (Prompts for External Draw Tools)

This file contains the raw **Mermaid** syntax source code for all the diagrams featured in the documentation. You can copy and paste this code directly into external rendering tools such as:
1. **Mermaid Live Editor** ([mermaid.live](https://mermaid.live))
2. **Draw.io** ([draw.io](https://draw.io) - Select '+' -> 'Advanced' -> 'Mermaid')
3. **Notion** (Insert a `/code` block and set language to `mermaid`)
4. **GitHub Markdown** (Fenced code block with `mermaid` tag)

---

## 1. High-Level System Architecture Diagram
This diagram shows the relationship between the client web application, the FastAPI server, the local FAISS index, and the Ollama server housing the specialized medical model.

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

## 2. Data Ingestion & Vector Database Construction Flowchart
This flowchart shows how the database ingestion script reads clinical datasets, encodes queries, and populates the FAISS Flat L2 index.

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

---

## 3. RAG Process Sequence Diagram
This diagram shows the sequence of network requests, mathematical computations, and vector matches occurring during a single symptom consult call.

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

## 4. Fine-Tuning Process (LoRA/QLoRA) Flowchart
This flowchart details the execution phases of fine-tuning BioMistral on a local device with quantization.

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

## 5. Offline Image Portability Strategy
This diagram shows the system export and import steps for shipping the Dockerized app to other offline workstations.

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
