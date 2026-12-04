"""Télécharge les modèles Qwen2.5 en local dans ./models/ pour travailler hors-ligne."""
import argparse
import sys
from pathlib import Path
from huggingface_hub import snapshot_download

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))
import config

STUDENT_MODELS = [
    "Qwen/Qwen2.5-0.5B-Instruct",
    "Qwen/Qwen2.5-1.5B-Instruct",
]

PROF_MODELS = STUDENT_MODELS + [
    "Qwen/Qwen2.5-3B-Instruct",
    "Qwen/Qwen2.5-7B-Instruct",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Téléchargement local des modèles Qwen2.5")
    parser.add_argument(
        "--profile",
        choices=["student", "prof"],
        default="student",
        help="Profil de téléchargement (student: 0.5B+1.5B | prof: ajoute 3B+7B)",
    )
    args = parser.parse_args()

    models = PROF_MODELS if args.profile == "prof" else STUDENT_MODELS
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)

    for model_id in models:
        target_dir = config.MODELS_DIR / model_id.replace("/", "__")
        print(f"\n>>> Téléchargement de {model_id} vers {target_dir} ...")
        snapshot_download(
            repo_id=model_id,
            local_dir=str(target_dir),
            ignore_patterns=["*.msgpack", "*.h5", "*.ot"],
        )
        print(f"OK : {model_id}")

    print("\nTous les modèles sont prêts pour une exécution hors-ligne.")


if __name__ == "__main__":
    main()
