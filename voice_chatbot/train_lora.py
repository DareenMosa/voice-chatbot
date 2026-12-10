"""LoRA/QLoRA fine-tuning script for Mistral/BioMistral medical models."""

import os
import json
import argparse
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer, SFTConfig
from datasets import Dataset

def parse_args():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser(description="Fine-tune BioMistral using QLoRA/LoRA")
    parser.add_argument("--model_id", type=str, default="BioMistral/BioMistral-7B", help="Base model HuggingFace ID")
    parser.add_argument("--dataset_path", type=str, default=os.path.join(base_dir, "HealthCareMagic-100k.json"), help="Path to local HealthCareMagic JSON")
    parser.add_argument("--output_dir", type=str, default=os.path.join(base_dir, "results", "lora_adapter"), help="Directory to save adapter")
    parser.add_argument("--subset_size", type=int, default=100, help="Number of records to use for quick training demonstration")
    parser.add_argument("--epochs", type=int, default=1, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=1, help="Training batch size")
    parser.add_argument("--learning_rate", type=float, default=2e-4, help="Learning rate")
    parser.add_argument("--use_qlora", action="store_true", default=False, help="Use 4-bit quantization (QLoRA)")
    return parser.parse_args()

def load_local_dataset(json_path: str, subset_size: int) -> Dataset:
    """Load local HealthCareMagic data and convert to HF Dataset."""
    print(f"[INFO] Loading training data from: {json_path}")
    if not os.path.exists(json_path):
        raise FileNotFoundError(f"Dataset path {json_path} does not exist.")
        
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
        
    records = []
    for item in data:
        if len(records) >= subset_size:
            break
        q = item.get("input", "").strip()
        a = item.get("output", "").strip()
        if q and a:
            # SFT prompt formatting
            prompt = f"Patient: {q}\nDoctor Solution: {a}"
            records.append({"text": prompt})
            
    print(f"[SUCCESS] Loaded subset size of {len(records)} records for training.")
    return Dataset.from_list(records)

def main():
    args = parse_args()
    
    # 1. Device check
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] Using device: {device.upper()}")
    
    # 2. BitsAndBytes Config for QLoRA
    bnb_config = None
    if args.use_qlora and device == "cuda":
        print("[INFO] Configuring 4-bit QLoRA Quantization...")
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True
        )
    
    # 3. Load Tokenizer & Model
    print(f"[INFO] Loading base model: {args.model_id}...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    tokenizer.pad_token = tokenizer.eos_token
    
    # Load model
    try:
        model = AutoModelForCausalLM.from_pretrained(
            args.model_id,
            quantization_config=bnb_config,
            device_map="auto" if device == "cuda" else None,
            torch_dtype=torch.float16 if device == "cuda" else torch.float32
        )
    except Exception as e:
        print(f"[WARNING] Failed to load target model {args.model_id}: {e}")
        print("[INFO] For safety, we will fall back to a smaller model (e.g., Qwen/Qwen2.5-0.5B) to test the training code pipeline.")
        fallback_model = "Qwen/Qwen2.5-0.5B"
        tokenizer = AutoTokenizer.from_pretrained(fallback_model)
        tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(
            fallback_model,
            device_map="auto" if device == "cuda" else None
        )
        
    if device == "cuda":
        model = prepare_model_for_kbit_training(model)
        
    # 4. LoRA Adapter Config
    print("[INFO] Setting up PEFT LoRA configuration...")
    lora_config = LoraConfig(
        r=8,
        lora_alpha=16,
        target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM"
    )
    
    # 5. Load Dataset
    dataset = load_local_dataset(args.dataset_path, args.subset_size)
    
    # 6. SFT Configuration
    training_args = SFTConfig(
        output_dir=os.path.dirname(args.output_dir),
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=4,
        warmup_steps=2,
        max_steps=10 if args.subset_size <= 100 else -1, # Set a ceiling steps count for test mode
        num_train_epochs=args.epochs,
        learning_rate=args.learning_rate,
        fp16=(device == "cuda"),
        bf16=False,
        logging_steps=1,
        save_strategy="no",
        report_to="none",
        dataset_text_field="text",
        max_length=512
    )
    
    # 7. SFT Training
    print("[INFO] Triggering fine-tuning process using SFTTrainer...")
    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset,
        processing_class=tokenizer,
        args=training_args,
        peft_config=lora_config
    )
    
    trainer.train()
    
    # 8. Save adapter
    print(f"[INFO] Saving LoRA adapter weight modifications to: {args.output_dir}")
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print("[SUCCESS] Fine-Tuning pipeline completed.")

if __name__ == "__main__":
    main()
