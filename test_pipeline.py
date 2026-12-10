"""Integration test suite to validate the Clinical RAG and Ollama LLM pipeline."""

import os
import sys
import argparse
import time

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

def main():
    parser = argparse.ArgumentParser(description="Test Clinical RAG pipeline end-to-end")
    parser.add_argument("--query", type=str, default="I have a severe cold and high temperature", 
                        help="Patient symptoms query to simulate")
    parser.add_argument("--model", type=str, default="biomistral", choices=["biomistral", "meditron"],
                        help="Specialized Ollama model to test")
    parser.add_argument("--no_ollama", action="store_true", help="Disable Ollama generation, test only local RAG fallback")
    args = parser.parse_args()

    kb_dir = os.path.join(current_dir, "voice_chatbot", "vector_kb_faiss")
    index_file = os.path.join(kb_dir, "index.faiss")

    if not os.path.exists(index_file):
        print(f"[ERROR] FAISS Vector index not found at {index_file}")
        print("Please run index generation first: python voice_chatbot/build_vector_kb.py --hcm_limit 1000")
        sys.exit(1)

    print(f"\n==========================================")
    print(f"[INFO] Clinical RAG Pipeline Test Suite")
    print(f"==========================================\n")
    print(f"Patient Symptoms: \"{args.query}\"")
    print(f"Target Model:     {args.model}")
    print(f"Ollama Mode:      {'DISABLED (Fallback only)' if args.no_ollama else 'ENABLED'}\n")

    # 1. Load Knowledge Base
    print("[INFO] Loading FAISS Knowledge Base...")
    kb_start = time.time()
    kb = MedicalKnowledgeBase(kb_dir=kb_dir)
    kb_latency = time.time() - kb_start
    print(f"[SUCCESS] KB loaded in {kb_latency:.2f} seconds ({len(kb.documents)} cases).")

    # 2. Test Retrieval
    print("\n[INFO] Querying local FAISS Vector Index...")
    retrieve_start = time.time()
    matches = kb.retrieve(args.query, top_k=3)
    retrieve_latency = time.time() - retrieve_start

    print(f"[SUCCESS] Retrieval completed in {retrieve_latency:.4f} seconds.")
    print(f"[INFO] Retrieved {len(matches)} matching database instances:")
    for i, match in enumerate(matches, 1):
        meta = match["metadata"]
        print(f"   [{i}] Score: {match['score']:.4f} | Source: {meta['source']}")
        print(f"       Question: {meta['question'][:90]}...")
        print(f"       Doctor:   {meta['answer'][:90]}...")

    # 3. Instantiate Agent
    agent = RAGMedicalAgent(kb, use_ollama=not args.no_ollama, model_name=args.model)

    # 4. Generate advice
    print(f"\n[INFO] Sending query + RAG context to Ollama ({agent.model_name})...")
    result = agent.generate_with_rag(args.query, force_model=args.model)

    # 5. Display finalized metrics and output
    print(f"\n==========================================")
    print(f"[SUCCESS] FINALIZED CLINICAL DECISION")
    print(f"==========================================\n")
    print(f"Suggested Diagnosis:   {result['diagnosis']}")
    print(f"Severity Risk Level:   {result['severity_level']} (Danger Code Color: {result['danger_color']})")
    print(f"RAG Match Confidence:  {result['confidence']:.2f}%")
    print(f"Total pipeline time:   {result['latency_seconds']:.2f} seconds")
    print(f"LLM model used:        {result.get('model_used', 'Fallback')}\n")
    
    print("[INFO] Advice Response Content:")
    print(result["explanation"])
    print(f"\n==========================================")

if __name__ == "__main__":
    main()
