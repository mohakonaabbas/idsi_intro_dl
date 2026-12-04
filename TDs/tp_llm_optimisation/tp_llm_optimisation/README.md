# TP : Optimisation et Spécialisation des LLM (PyTorch pur)

Ce dépôt contient l'ensemble du TP couvrant :
1. **KV Caching** (`01_kv_caching.ipynb`)
2. **Quantification FP32 -> INT8** (`02_quantization_int8.ipynb`)
3. **Speculative Decoding** (`03_speculative_decoding.ipynb`)
4. **Fine-tuning local avec LoRA** (`04_lora_finetuning.ipynb`)
5. **Distillation de connaissances hors-ligne** (`05_distillation.ipynb`)

Deux versions des notebooks sont fournies :
- `notebooks_etudiants/` : version avec blocs `# TODO` à compléter.
- `notebooks_corriges/` : solution complète prête à l'exécution.

---

## 1. Installation

### Côté Étudiant (CPU, 8-16 Go RAM)
```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements_student_cpu.txt
```

### Côté Enseignant (RTX 4090 16 Go VRAM, CUDA 12.6)
```bash
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements_prof_gpu.txt
```

---

## 2. Préparation (à lancer dans l'ordre)

### Étape 1 : Télécharger les modèles en local
```bash
# Étudiants (Qwen2.5-0.5B + Qwen2.5-1.5B)
python scripts/01_download_models.py --profile student

# Enseignant (ajoute Qwen2.5-3B + Qwen2.5-7B)
python scripts/01_download_models.py --profile prof
```

### Étape 2 : Générer le dataset fil rouge (350 tickets IT -> JSON)
```bash
python scripts/02_generate_dataset.py
```
Produit `data/tickets_json.jsonl` et `data/prompts_bench.json`.

### Étape 3 (Enseignant uniquement, sur RTX 4090) : Pré-calculer les logits Teacher
```bash
python scripts/03_prep_prof_logits.py --int8
```
Produit `data/teacher_logits_top32.pt` (~25-35 Mo) à distribuer aux étudiants pour le Module 5.

---

## 3. Configuration du profil

Dans `config.py`, ajustez la ligne :
```python
PROFILE = "STUDENT_CPU"  # ou "PROF_GPU"
```
