"""Fonctions utilitaires partagées par tous les notebooks du TP."""
from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import psutil
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer
import io
import config

REQUIRED_JSON_KEYS = ("categorie", "priorite", "service", "action")

SYSTEM_PROMPT = (
    "Tu es un assistant IT. Extrais les informations du ticket suivant "
    "et réponds UNIQUEMENT par un objet JSON valide contenant les clés : "
    "categorie, priorite, service, action."
)


class Timer:
    """Chronomètre précis (synchronisé avec CUDA si sur GPU)."""

    def __init__(self, device: torch.device | None = None):
        self.device = device or config.DEVICE
        self.elapsed: float = 0.0

    def __enter__(self) -> "Timer":
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        self._start = time.perf_counter()
        return self

    def __exit__(self, *args: Any) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        self.elapsed = time.perf_counter() - self._start


def get_memory_usage_mb() -> Dict[str, float]:
    """Retourne la RAM utilisée par le processus (et la VRAM si CUDA)."""
    process = psutil.Process(os.getpid())
    info = {"ram_mb": process.memory_info().rss / (1024 ** 2)}
    if torch.cuda.is_available():
        info["vram_allocated_mb"] = torch.cuda.memory_allocated() / (1024 ** 2)
        info["vram_peak_mb"] = torch.cuda.max_memory_allocated() / (1024 ** 2)
    return info


def get_model_size_mb(model: nn.Module) -> float:
    """Calcule la taille exacte en Mo des paramètres et buffers d'un modèle."""
    total_bytes = 0
    for p in model.parameters():
        total_bytes += p.numel() * p.element_size()
    for b in model.buffers():
        total_bytes += b.numel() * b.element_size()
    return total_bytes / (1024 ** 2)


def print_hardware_summary() -> None:
    """Affiche le profil actif et les ressources matérielles."""
    print(f"Profil actif : {config.PROFILE}")
    print(f"Device       : {config.DEVICE} | Dtype par défaut : {config.DEFAULT_DTYPE}")
    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        vram = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        print(f"GPU          : {name} ({vram:.1f} Go VRAM)")
    else:
        ram = psutil.virtual_memory().total / (1024 ** 3)
        print(f"CPU Cores    : {os.cpu_count()} | RAM totale : {ram:.1f} Go")


def load_model_and_tokenizer(
    hf_model_name: str,
    dtype: torch.dtype | None = None,
    device: torch.device | None = None,
) -> Tuple[AutoModelForCausalLM, AutoTokenizer]:
    """Charge un modèle Qwen2.5 et son tokenizer depuis le cache local ou HF."""
    model_path = config.resolve_model_path(hf_model_name)
    dtype = dtype or config.DEFAULT_DTYPE
    device = device or config.DEVICE

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
    )
    model.to(device)
    model.eval()
    return model, tokenizer


def load_tickets(path: Path | None = None) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Charge le dataset JSONL et sépare train / val."""
    path = path or config.TICKETS_PATH
    train_data, val_data = [], []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if row["split"] == "train":
                train_data.append(row)
            else:
                val_data.append(row)
    return train_data, val_data


def format_ticket_prompt(ticket_text: str) -> str:
    """Formate un ticket en prompt compact et déterministe."""
    return (
        f"Système: {SYSTEM_PROMPT}\n"
        f"Ticket: {ticket_text}\n"
        f"JSON:"
    )


def validate_json_output(generated_text: str) -> Tuple[bool, Dict[str, Any] | None]:
    """Vérifie si la sortie contient un JSON valide avec toutes les clés attendues."""
    match = re.search(r"\{.*?\}", generated_text, flags=re.DOTALL)
    if not match:
        return False, None
    try:
        parsed = json.loads(match.group(0))
    except json.JSONDecodeError:
        return False, None
    if not isinstance(parsed, dict):
        return False, None
    is_valid = all(k in parsed and isinstance(parsed[k], str) and len(parsed[k]) > 0 for k in REQUIRED_JSON_KEYS)
    return is_valid, parsed


def quantize_weight_per_channel(weight_fp32: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Quantification linéaire symétrique per-channel (utilisée dans Modules 2, 3, prep)."""
    max_abs = weight_fp32.abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
    scale = (max_abs / 127.0).to(torch.float16)
    w_int8 = torch.round(weight_fp32 / scale.to(weight_fp32.dtype)).clamp(-127, 127).to(torch.int8)
    return w_int8, scale.squeeze(1)


class Int8Linear(nn.Module):
    """Couche linéaire quantifiée INT8 (poids stockés en int8, déquantifiés à la volée)."""

    def __init__(self, linear: nn.Linear):
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        w_int8, scale = quantize_weight_per_channel(linear.weight.detach().float())
        self.register_buffer("weight_int8", w_int8)
        self.register_buffer("scale", scale)
        if linear.bias is not None:
            self.register_buffer("bias", linear.bias.detach().clone())
        else:
            self.bias = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight_int8.to(x.dtype) * self.scale.to(x.dtype).unsqueeze(1)
        bias = self.bias.to(x.dtype) if self.bias is not None else None
        return nn.functional.linear(x, w, bias)


def quantize_model_int8(model: nn.Module, skip_names: Tuple[str, ...] = ("lm_head",)) -> nn.Module:
    """Remplace récursivement les nn.Linear par Int8Linear."""
    for name, module in list(model.named_children()):
        if any(s in name for s in skip_names):
            continue
        if isinstance(module, nn.Linear):
            setattr(model, name, Int8Linear(module))
        else:
            quantize_model_int8(module, skip_names=skip_names)
    return model


def get_serialized_model_size_mb(model: nn.Module) -> float:
    """Mesure la taille réelle du state_dict en Mo (inclut les poids packés INT8 natifs)."""
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.tell() / (1024 ** 2)