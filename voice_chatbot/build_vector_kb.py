"""Ingest medical QA datasets and construct a FAISS-based vector database."""

import os
import json
import pickle
import argparse
import time
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss

# Set paths
_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_LOCAL_JSON = os.path.join(_BASE_DIR, "HealthCareMagic-100k.json")
DEFAULT_OUTPUT_DIR = os.path.join(_BASE_DIR, "vector_kb_faiss")

def parse_args():
    parser = argparse.ArgumentParser(description="Build FAISS Vector Knowledge Base for Medical RAG")
    parser.add_argument("--hcm_path", type=str, default=DEFAULT_LOCAL_JSON, help="Path to HealthCareMagic-100k.json")
    parser.add_argument("--output_dir", type=str, default=DEFAULT_OUTPUT_DIR, help="Output directory for index")
    parser.add_argument("--hcm_limit", type=int, default=2000, help="Max HealthCareMagic records to index (0 for unlimited)")
    parser.add_argument("--icliniq_limit", type=int, default=1000, help="Max iCliniq records to index (0 for unlimited)")
    parser.add_argument("--model_name", type=str, default="all-MiniLM-L6-v2", help="SentenceTransformer model name")
    return parser.parse_args()

def load_healthcare_magic(file_path: str, limit: int):
    """Load local HealthCareMagic dataset."""
    print(f"[INFO] Loading local HealthCareMagic dataset from: {file_path}")
    if not os.path.exists(file_path):
        print(f"[WARNING] HealthCareMagic file not found at {file_path}. Skipping.")
        return []
    
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        
        records = []
        for i, item in enumerate(data):
            if limit > 0 and len(records) >= limit:
                break
            # Expecting 'input' as question, 'output' as answer
            q = item.get("input", "").strip()
            a = item.get("output", "").strip()
            if q and a:
                records.append({
                    "question": q,
                    "answer": a,
                    "source": "HealthCareMagic"
                })
        print(f"[SUCCESS] Loaded {len(records)} records from HealthCareMagic.")
        return records
    except Exception as e:
        print(f"[ERROR] Error loading HealthCareMagic: {e}")
        return []

def load_icliniq(limit: int):
    """Load iCliniq dataset dynamically from HuggingFace."""
    print("[INFO] Attempting to load iCliniq dataset from Hugging Face...")
    try:
        from datasets import load_dataset
        # Load 'lavita/ChatDoctor-iCliniq'
        dataset = load_dataset("lavita/ChatDoctor-iCliniq", split="train", trust_remote_code=True)
        
        records = []
        for i, item in enumerate(dataset):
            if limit > 0 and len(records) >= limit:
                break
            q = item.get("input", "").strip()
            # Try to get the official iCliniq doctor answer, fallback to ChatDoctor answer
            a = item.get("answer_icliniq", "") or item.get("answer_chatdoctor", "") or item.get("output", "")
            a = a.strip()
            if q and a:
                records.append({
                    "question": q,
                    "answer": a,
                    "source": "iCliniq"
                })
        print(f"[SUCCESS] Loaded {len(records)} records from Hugging Face iCliniq.")
        return records
    except Exception as e:
        print(f"[WARNING] Failed to load iCliniq dataset from Hugging Face: {e}")
        print("[INFO] The pipeline will proceed using only the local HealthCareMagic dataset.")
        return []

def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 1. Load data
    hcm_records = load_healthcare_magic(args.hcm_path, args.hcm_limit)
    icliniq_records = load_icliniq(args.icliniq_limit)
    
    all_records = hcm_records + icliniq_records
    if not all_records:
        print("[ERROR] No medical records loaded. Aborting build.")
        return
    
    print(f"[INFO] Total merged records to index: {len(all_records)}")
    
    # 2. Load model
    print(f"[INFO] Loading embedding model: {args.model_name}...")
    model = SentenceTransformer(args.model_name)
    
    # 3. Generate embeddings
    print("[INFO] Generating sentence embeddings (this might take a moment)...")
    start_time = time.time()
    
    questions = [r["question"] for r in all_records]
    embeddings = model.encode(questions, show_progress_bar=True, convert_to_numpy=True)
    
    # 4. Build FAISS index
    dimension = embeddings.shape[1]
    print(f"[INFO] Initializing FAISS IndexFlatL2 with dimension {dimension}...")
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings.astype("float32"))
    
    # 5. Save index and records
    index_file = os.path.join(args.output_dir, "index.faiss")
    docs_file = os.path.join(args.output_dir, "documents.pkl")
    
    faiss.write_index(index, index_file)
    with open(docs_file, "wb") as f:
        pickle.dump(all_records, f)
        
    duration = time.time() - start_time
    print(f"\n[SUCCESS] Vector Knowledge Base built in {duration:.2f} seconds!")
    print(f"[INFO] Index file saved: {index_file}")
    print(f"[INFO] Documents metadata saved: {docs_file}")

if __name__ == "__main__":
    main()
