"""Wrapper script to trigger LoRA fine-tuning on local datasets."""

import os
import sys
import subprocess
import argparse

def main():
    parser = argparse.ArgumentParser(description="Trigger LoRA fine-tuning of medical LLM")
    parser.add_argument("--model", type=str, default="BioMistral/BioMistral-7B", help="Base model HuggingFace ID")
    parser.add_argument("--subset", type=int, default=10, help="Number of records to use for test training (default 10)")
    parser.add_argument("--epochs", type=int, default=1, help="Number of epochs")
    parser.add_argument("--lr", type=float, default=2e-4, help="Learning rate")
    parser.add_argument("--use_qlora", action="store_true", default=False, help="Enable 4-bit QLoRA")
    
    args = parser.parse_args()
    
    # Calculate file paths
    current_dir = os.path.dirname(os.path.abspath(__file__))
    train_script = os.path.join(current_dir, "voice_chatbot", "train_lora.py")
    dataset_path = os.path.join(current_dir, "voice_chatbot", "HealthCareMagic-100k.json")
    output_dir = os.path.join(current_dir, "voice_chatbot", "results", "lora_adapter")
    
    cmd = [
        sys.executable,
        train_script,
        "--model_id", args.model,
        "--dataset_path", dataset_path,
        "--output_dir", output_dir,
        "--subset_size", str(args.subset),
        "--epochs", str(args.epochs),
        "--learning_rate", str(args.lr)
    ]
    
    if args.use_qlora:
        cmd.append("--use_qlora")
        
    print(f"[INFO] Starting training command:")
    print(" ".join(cmd))
    print("\n------------------ TRAINING LOGS ------------------")
    
    try:
        # Run training script and pipe output
        process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in process.stdout:
            print(line, end="")
        process.wait()
        
        if process.returncode == 0:
            print("\n[SUCCESS] Training finished successfully!")
        else:
            print(f"\n[ERROR] Training failed with exit code: {process.returncode}")
            sys.exit(process.returncode)
            
    except Exception as e:
        print(f"\n[ERROR] Error launching training subprocess: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
