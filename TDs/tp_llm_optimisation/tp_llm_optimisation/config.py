"""Configuration centrale du TP : switch unique STUDENT_CPU / PROF_GPU."""
from pathlib import Path
import torch

# ==============================================================================
# CHOIX DU PROFIL : "STUDENT_CPU" ou "PROF_GPU"
# ==============================================================================
PROFILE = "STUDENT_CPU"

ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"

TICKETS_PATH = DATA_DIR / "tickets_json.jsonl"
PROMPTS_BENCH_PATH = DATA_DIR / "prompts_bench.json"
TEACHER_LOGITS_PATH = DATA_DIR / "teacher_logits_top32.pt"

if PROFILE == "PROF_GPU" and torch.cuda.is_available():
    
    DEVICE = torch.device("cuda")
    DEFAULT_DTYPE = torch.bfloat16
    BASE_MODEL_NAME = "Qwen/Qwen2.5-3B-Instruct"
    DRAFT_MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
    TARGET_MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"
    TEACHER_MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"
    STUDENT_MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
else:
    print("Here")
    PROFILE = "STUDENT_CPU"
    DEVICE = torch.device("cpu")
    DEFAULT_DTYPE = torch.float32
    BASE_MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
    DRAFT_MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
    TARGET_MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
    TEACHER_MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"
    STUDENT_MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"


def resolve_model_path(hf_model_name: str) -> str:
    """Retourne le chemin local dans ./models/ s'il existe, sinon l'ID HuggingFace."""
    local_dir = MODELS_DIR / hf_model_name.replace("/", "__")
    if local_dir.exists() and any(local_dir.iterdir()):
        return str(local_dir)
    return hf_model_name
