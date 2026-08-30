"""
Online Model Sync Engine for LocalAI Advisor
Dynamically discovers and updates state-of-the-art LLMs from Hugging Face & Ollama APIs.
Ensures the app stays permanently future-proof with offline-first local caching.
"""

import os
import sys
import json
import re
import urllib.request
import urllib.error
from typing import List, Dict, Any, Optional
from datetime import datetime

from model_database import (
    AIModel,
    ModelCategory,
    QuantProfile,
    MODEL_CATALOG,
)


def get_cache_file_path() -> str:
    """Returns local cache path in AppData or project directory."""
    app_data = os.getenv("APPDATA")
    if app_data:
        target_dir = os.path.join(app_data, "LocalAI-Advisor")
    else:
        target_dir = os.path.dirname(os.path.abspath(__file__))
    os.makedirs(target_dir, exist_ok=True)
    return os.path.join(target_dir, "models_cache.json")


class OnlineModelSync:
    """Fetches trending GGUF models from Hugging Face and merges with local catalog."""

    HF_API_URLS = [
        # Top trending GGUF models
        "https://huggingface.co/api/models?search=gguf&sort=downloads&direction=-1&limit=50",
        # Top trending text generation models
        "https://huggingface.co/api/models?pipeline_tag=text-generation&sort=trendingScore&direction=-1&limit=30",
    ]

    @classmethod
    def load_cached_models(cls) -> List[AIModel]:
        """Loads previously synced models from local JSON cache, or falls back to built-ins."""
        cache_path = get_cache_file_path()
        if os.path.exists(cache_path):
            try:
                with open(cache_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    cached_models = []
                    for item in data.get("models", []):
                        m = cls._dict_to_model(item)
                        if m:
                            cached_models.append(m)
                    if cached_models:
                        return cls._merge_with_builtins(cached_models)
            except Exception:
                pass
        return list(MODEL_CATALOG)

    @classmethod
    def fetch_latest_models(cls, timeout: int = 6) -> tuple[List[AIModel], str]:
        """Queries Hugging Face API to find new and trending LLMs, saves to cache."""
        headers = {
            "User-Agent": "LocalAI-Advisor/1.1.0 (Windows; Hardware Model Advisor)",
            "Accept": "application/json",
        }

        discovered_models: List[AIModel] = []
        sync_status = "Başarılı"

        for url in cls.HF_API_URLS:
            try:
                req = urllib.request.Request(url, headers=headers)
                with urllib.request.urlopen(req, timeout=timeout) as response:
                    if response.status == 200:
                        raw_data = response.read().decode("utf-8")
                        items = json.loads(raw_data)
                        for item in items:
                            parsed = cls._parse_hf_model(item)
                            if parsed:
                                discovered_models.append(parsed)
            except Exception as e:
                sync_status = f"Bağlantı uyarısı: {str(e)}"
                continue

        if not discovered_models:
            return cls.load_cached_models(), "İnternet bağlantısı kurulamadı (Çevrimdışı veritabanı kullanılıyor)"

        # Merge discovered with built-ins (built-ins take priority for curated descriptions)
        merged = cls._merge_with_builtins(discovered_models)

        # Save to local cache
        cls._save_to_cache(merged)

        return merged, f"Hugging Face ile senkronize edildi ({len(merged)} model güncel)"

    @classmethod
    def _parse_hf_model(cls, item: Dict[str, Any]) -> Optional[AIModel]:
        repo_id = item.get("id") or item.get("modelId")
        if not repo_id:
            return None

        # Clean repo name
        parts = repo_id.split("/")
        author = parts[0] if len(parts) > 1 else "HuggingFace"
        raw_name = parts[-1]

        # Ignore non-LLM embeddings/diffusers
        lower_name = raw_name.lower()
        if any(x in lower_name for x in ["embed", "bert", "bge", "rerank", "whisper", "tts", "diffusion", "flux", "stable"]):
            return None

        # Extract Parameter Count (e.g. 1B, 3B, 7B, 8B, 14B, 32B, 70B)
        param_match = re.search(r"(\d+(?:\.\d+)?)\s*b\b", lower_name)
        if param_match:
            try:
                params_b = float(param_match.group(1))
            except ValueError:
                params_b = 7.0
        elif "70b" in lower_name:
            params_b = 70.0
        elif "32b" in lower_name:
            params_b = 32.0
        elif "14b" in lower_name:
            params_b = 14.0
        elif "8b" in lower_name or "7b" in lower_name:
            params_b = 8.0
        elif "3b" in lower_name:
            params_b = 3.0
        elif "1b" in lower_name:
            params_b = 1.0
        else:
            params_b = 7.0

        # Determine Category
        if any(x in lower_name for x in ["r1", "reasoning", "think", "phi-4", "o1", "logic"]):
            category = ModelCategory.REASONING
            reasoning_score = 9
            coding_score = 8
            general_score = 8
        elif any(x in lower_name for x in ["coder", "code", "dev", "starcoder", "sql"]):
            category = ModelCategory.CODING
            coding_score = 10
            reasoning_score = 8
            general_score = 8
        elif any(x in lower_name for x in ["vision", "vl", "minicpm-v", "moondream", "visual"]):
            category = ModelCategory.VISION
            coding_score = 7
            reasoning_score = 8
            general_score = 8
        elif params_b <= 3.5:
            category = ModelCategory.LIGHTWEIGHT
            coding_score = 6
            reasoning_score = 6
            general_score = 7
        else:
            category = ModelCategory.GENERAL
            coding_score = 8
            reasoning_score = 8
            general_score = 9

        # Clean display name
        display_name = raw_name.replace("-GGUF", "").replace("-gguf", "").replace("_", " ").strip()

        # Dynamic Memory Footprint Calculation formulas for GGUF
        # Base size ~ (parameters * bytes_per_weight)
        q4_size = round(max(0.6, (params_b * 0.62) + 0.3), 1)
        q5_size = round(max(0.8, (params_b * 0.74) + 0.4), 1)
        q8_size = round(max(1.2, (params_b * 1.08) + 0.5), 1)

        quant_profiles = {
            "Q4_K_M": QuantProfile(
                "Q4_K_M",
                file_size_gb=q4_size,
                min_vram_gb_4k=round(q4_size + 0.8, 1),
                min_vram_gb_8k=round(q4_size + 1.6, 1),
                min_ram_gb_cpu=round((q4_size * 1.35) + 1.2, 1),
                quality_score=8,
                description="4-bit standart kuantizasyon",
            ),
            "Q5_K_M": QuantProfile(
                "Q5_K_M",
                file_size_gb=q5_size,
                min_vram_gb_4k=round(q5_size + 0.9, 1),
                min_vram_gb_8k=round(q5_size + 1.8, 1),
                min_ram_gb_cpu=round((q5_size * 1.35) + 1.3, 1),
                quality_score=9,
                description="5-bit yüksek kaliteli versiyon",
            ),
            "Q8_0": QuantProfile(
                "Q8_0",
                file_size_gb=q8_size,
                min_vram_gb_4k=round(q8_size + 1.2, 1),
                min_vram_gb_8k=round(q8_size + 2.2, 1),
                min_ram_gb_cpu=round((q8_size * 1.4) + 1.5, 1),
                quality_score=10,
                description="8-bit maksimum doğruluk",
            ),
        }

        # Ollama name guess
        clean_ollama_tag = re.sub(r"[^a-zA-Z0-9\.\:\-]", "", raw_name.lower().replace("-gguf", ""))
        if "llama-3.2" in lower_name:
            ollama_tag = f"llama3.2:{int(params_b)}b" if params_b in [1, 3] else "llama3.2"
        elif "llama-3.1" in lower_name:
            ollama_tag = f"llama3.1:{int(params_b)}b" if params_b in [8, 70] else "llama3.1"
        elif "qwen2.5-coder" in lower_name:
            ollama_tag = f"qwen2.5-coder:{int(params_b)}b"
        elif "qwen2.5" in lower_name:
            ollama_tag = f"qwen2.5:{int(params_b)}b"
        elif "deepseek-r1" in lower_name:
            ollama_tag = f"deepseek-r1:{int(params_b)}b"
        elif "phi-4" in lower_name:
            ollama_tag = "phi4"
        elif "gemma-2" in lower_name or "gemma2" in lower_name:
            ollama_tag = f"gemma2:{int(params_b)}b"
        else:
            ollama_tag = clean_ollama_tag[:20]

        return AIModel(
            id=f"hf-{repo_id.replace('/', '-').lower()}",
            name=display_name,
            author=author,
            category=category,
            parameters_b=params_b,
            description=f"Hugging Face üzerinde popüler {author} modeli ({params_b}B parametre).",
            turkish_support=4 if ("qwen" in lower_name or "llama" in lower_name) else 3,
            coding_score=coding_score,
            reasoning_score=reasoning_score,
            general_score=general_score,
            ollama_name=ollama_tag,
            ollama_run_cmd=f"ollama run {ollama_tag}",
            lm_studio_search=raw_name,
            huggingface_repo=repo_id,
            quant_profiles=quant_profiles,
            default_quant="Q4_K_M",
            strengths=["Hugging Face Güncel Model", "GGUF Uyumlu", f"{params_b}B Parametre"],
            recommended_min_vram=round(q4_size + 0.8, 1),
            recommended_min_ram=round((q4_size * 1.35) + 1.2, 1),
        )

    @classmethod
    def _merge_with_builtins(cls, discovered: List[AIModel]) -> List[AIModel]:
        """Merges built-in curated models with online discovered models, ensuring zero duplicates."""
        merged_dict: Dict[str, AIModel] = {}
        seen_names = set()

        # 1. Add all built-ins first (curated quality)
        for m in MODEL_CATALOG:
            norm_name = m.name.lower().replace(" ", "").replace("-", "")
            merged_dict[m.id] = m
            seen_names.add(norm_name)
            seen_names.add(m.huggingface_repo.lower())

        # 2. Add newly discovered models if not already in built-in
        for d in discovered:
            norm_name = d.name.lower().replace(" ", "").replace("-", "")
            repo_key = d.huggingface_repo.lower()

            if norm_name not in seen_names and repo_key not in seen_names and d.id not in merged_dict:
                merged_dict[d.id] = d
                seen_names.add(norm_name)
                seen_names.add(repo_key)

        return list(merged_dict.values())

    @classmethod
    def _save_to_cache(cls, models: List[AIModel]):
        cache_path = get_cache_file_path()
        try:
            data = {
                "last_updated": datetime.now().isoformat(),
                "model_count": len(models),
                "models": [cls._model_to_dict(m) for m in models],
            }
            with open(cache_path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
        except Exception:
            pass

    @classmethod
    def _model_to_dict(cls, m: AIModel) -> Dict[str, Any]:
        return {
            "id": m.id,
            "name": m.name,
            "author": m.author,
            "category": m.category.value,
            "parameters_b": m.parameters_b,
            "description": m.description,
            "turkish_support": m.turkish_support,
            "coding_score": m.coding_score,
            "reasoning_score": m.reasoning_score,
            "general_score": m.general_score,
            "ollama_name": m.ollama_name,
            "ollama_run_cmd": m.ollama_run_cmd,
            "lm_studio_search": m.lm_studio_search,
            "huggingface_repo": m.huggingface_repo,
            "default_quant": m.default_quant,
            "strengths": m.strengths,
            "quant_profiles": {
                k: {
                    "quant_name": q.quant_name,
                    "file_size_gb": q.file_size_gb,
                    "min_vram_gb_4k": q.min_vram_gb_4k,
                    "min_vram_gb_8k": q.min_vram_gb_8k,
                    "min_ram_gb_cpu": q.min_ram_gb_cpu,
                    "quality_score": q.quality_score,
                    "description": q.description,
                }
                for k, q in m.quant_profiles.items()
            },
        }

    @classmethod
    def _dict_to_model(cls, d: Dict[str, Any]) -> Optional[AIModel]:
        try:
            # Map category string back to enum
            cat_val = d.get("category", ModelCategory.GENERAL.value)
            category = ModelCategory.GENERAL
            for c in ModelCategory:
                if c.value == cat_val:
                    category = c
                    break

            quants = {}
            for q_name, q_data in d.get("quant_profiles", {}).items():
                quants[q_name] = QuantProfile(
                    quant_name=q_data.get("quant_name", q_name),
                    file_size_gb=q_data.get("file_size_gb", 4.0),
                    min_vram_gb_4k=q_data.get("min_vram_gb_4k", 5.0),
                    min_vram_gb_8k=q_data.get("min_vram_gb_8k", 6.0),
                    min_ram_gb_cpu=q_data.get("min_ram_gb_cpu", 8.0),
                    quality_score=q_data.get("quality_score", 8),
                    description=q_data.get("description", ""),
                )

            return AIModel(
                id=d["id"],
                name=d["name"],
                author=d["author"],
                category=category,
                parameters_b=d.get("parameters_b", 7.0),
                description=d.get("description", ""),
                turkish_support=d.get("turkish_support", 4),
                coding_score=d.get("coding_score", 8),
                reasoning_score=d.get("reasoning_score", 8),
                general_score=d.get("general_score", 8),
                ollama_name=d.get("ollama_name", ""),
                ollama_run_cmd=d.get("ollama_run_cmd", ""),
                lm_studio_search=d.get("lm_studio_search", ""),
                huggingface_repo=d.get("huggingface_repo", ""),
                quant_profiles=quants,
                default_quant=d.get("default_quant", "Q4_K_M"),
                strengths=d.get("strengths", []),
            )
        except Exception:
            return None


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    print("Hugging Face API'den en yeni modeller sorgulanıyor...")
    models, status = OnlineModelSync.fetch_latest_models()
    print(f"Durum: {status}")
    print(f"Toplam Model Sayısı: {len(models)}")
    for m in models[:5]:
        print(f"  - {m.name} ({m.author} | {m.parameters_b}B) -> {m.category.value}")
