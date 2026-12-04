"""[ENSEIGNANT - RTX 4090] Pré-calcule les Top-32 logits du Teacher (Qwen2.5-7B) pour le Module 5."""
import argparse
import json
import sys
from pathlib import Path

import torch
from tqdm import tqdm

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))
import config
import utils


def main() -> None:
    parser = argparse.ArgumentParser(description="Pré-calcul des Top-K logits Teacher (Qwen2.5-7B)")
    parser.add_argument("--top_k", type=int, default=32, help="Nombre de top logits à conserver par token")
    parser.add_argument("--max_samples", type=int, default=300, help="Nombre d'exemples train à traiter")
    parser.add_argument("--int8", action="store_true", help="Quantifier le Teacher en INT8 (~7.5 Go VRAM)")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device : {device} | Modèle Teacher : {config.TEACHER_MODEL_NAME}")

    # Chargement sur CPU puis quantification INT8 optionnelle avant transfert GPU (évite OOM sur 16 Go WDDM)
    model_path = config.resolve_model_path(config.TEACHER_MODEL_NAME)
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
    )
    if args.int8:
        print("Quantification INT8 du Teacher avant transfert GPU...")
        model = utils.quantize_model_int8(model)

    model.to(device)
    model.eval()
    print(f"Taille modèle Teacher : {utils.get_model_size_mb(model):.1f} Mo")

    train_data, _ = utils.load_tickets()
    train_data = train_data[: args.max_samples]

    saved_records = []
    with torch.no_grad():
        for row in tqdm(train_data, desc="Extraction Top-K logits"):
            prompt = utils.format_ticket_prompt(row["ticket"])
            answer = " " + json.dumps(row["target"], ensure_ascii=False) + tokenizer.eos_token

            prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
            answer_ids = tokenizer(answer, add_special_tokens=False)["input_ids"]
            full_ids = torch.tensor([prompt_ids + answer_ids], dtype=torch.long, device=device)

            logits = model(input_ids=full_ids).logits[0]  # [seq_len, vocab]
            # Les logits qui prédisent answer_ids[j] sont à la position len(prompt_ids) - 1 + j
            start = len(prompt_ids) - 1
            end = start + len(answer_ids)
            ans_logits = logits[start:end]  # [ans_len, vocab]

            top_vals, top_idx = torch.topk(ans_logits, k=args.top_k, dim=-1)
            saved_records.append({
                "id": row["id"],
                "prompt_len": len(prompt_ids),
                "answer_ids": torch.tensor(answer_ids, dtype=torch.int32),
                "top_indices": top_idx.to(torch.int32).cpu(),
                "top_values": top_vals.to(torch.float16).cpu(),
            })

    payload = {
        "teacher_model": config.TEACHER_MODEL_NAME,
        "top_k": args.top_k,
        "records": saved_records,
    }
    torch.save(payload, config.TEACHER_LOGITS_PATH)
    size_mb = config.TEACHER_LOGITS_PATH.stat().st_size / (1024 ** 2)
    print(f"\nFichier sauvegardé : {config.TEACHER_LOGITS_PATH} ({size_mb:.2f} Mo)")


if __name__ == "__main__":
    main()
