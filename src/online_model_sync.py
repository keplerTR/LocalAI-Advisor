"""
Online Model Sync Engine for LocalAI Advisor
Robust, safe parsing of Hugging Face models with comprehensive error handling,
advanced parameter extraction (including MoE, decimals, and edge cases),
and offline-first persistent caching.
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
    try:
        os.makedirs(target_dir, exist_ok=True)
    except Exception:
        pass
    return os.path.join(target_dir, "models_cache.json")


class OnlineModelSync:
    """Fetches and safely parses trending GGUF & LLM models from Hugging Face."""

    @classmethod
    def get_cache_age_minutes(cls) -> float:
        """Returns how many minutes ago the cache was last updated. Returns float('inf') if no cache."""
        try:
            cache_path = get_cache_file_path()
            if not os.path.exists(cache_path):
                return float('inf')
            with open(cache_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            last_updated = data.get('last_updated', '')
            if not last_updated:
                return float('inf')
            from datetime import datetime
            dt = datetime.fromisoformat(last_updated)
            elapsed = (datetime.now() - dt).total_seconds() / 60.0
            return max(0.0, elapsed)
        except Exception:
            return float('inf')

    HF_API_URLS = [
        "https://huggingface.co/api/models?search=gguf&sort=downloads&direction=-1&limit=60&full=true",
        "https://huggingface.co/api/models?search=mistral&sort=downloads&direction=-1&limit=30&full=true",
        "https://huggingface.co/api/models?search=dolphin&sort=downloads&direction=-1&limit=30&full=true",
        "https://huggingface.co/api/models?pipeline_tag=text-generation&sort=trendingScore&direction=-1&limit=40&full=true",
        "https://huggingface.co/api/models?search=gguf&sort=lastModified&direction=-1&limit=50&full=true",
    ]

    # Non-LLM keywords to strictly ignore
    NON_LLM_KEYWORDS = [
        "embed", "bert", "bge", "rerank", "whisper", "tts", "diffusion", "flux",
        "stable-diffusion", "sdxl", "lora", "adapter", "vae", "unet", "controlnet",
        "depth", "segmentation", "clip", "speech", "audio", "voice", "classifier",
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
    def fetch_latest_models(cls, timeout: int = 7) -> tuple[List[AIModel], str, str]:
        """Queries Hugging Face API to discover new and trending LLMs with network safety."""
        headers = {
            "User-Agent": "LocalAI-Advisor/1.3.0 (Windows; Hardware Model Advisor)",
            "Accept": "application/json",
        }

        discovered_models: List[AIModel] = []
        sync_status = "Success"

        for url in cls.HF_API_URLS:
            try:
                req = urllib.request.Request(url, headers=headers)
                with urllib.request.urlopen(req, timeout=timeout) as response:
                    if response.status == 200:
                        raw_data = response.read().decode("utf-8")
                        items = json.loads(raw_data)
                        if isinstance(items, list):
                            for item in items:
                                if isinstance(item, dict):
                                    parsed = cls._safe_parse_hf_model(item)
                                    if parsed:
                                        discovered_models.append(parsed)
            except urllib.error.URLError as e:
                sync_status = f"Connection error: {getattr(e, 'reason', str(e))}"
                continue
            except Exception as e:
                sync_status = f"Parsing warning: {str(e)}"
                continue

        if not discovered_models:
            cached = cls.load_cached_models()
            last_ts = ""
            try:
                with open(get_cache_file_path(), 'r', encoding='utf-8') as f:
                    last_ts = json.load(f).get('last_updated', '')
            except Exception:
                pass
            return cached, "Could not reach Hugging Face (Using cached offline database)", last_ts

        # Merge discovered with built-ins (built-ins take priority for curated metadata)
        merged = cls._merge_with_builtins(discovered_models)

        # Save to local cache
        ts = datetime.now().isoformat()
        cls._save_to_cache(merged, ts)

        return merged, f"Synced with Hugging Face ({len(merged)} models up to date)", ts

    @classmethod
    def _safe_parse_hf_model(cls, item: Dict[str, Any]) -> Optional[AIModel]:
        """Safely extracts metadata, parameter size, and memory requirements with zero crash risk."""
        try:
            repo_id = str(item.get("id") or item.get("modelId") or "").strip()
            if not repo_id or "/" not in repo_id:
                return None

            parts = repo_id.split("/")
            author = parts[0].strip() if len(parts) > 1 else "HuggingFace"
            raw_name = parts[-1].strip()
            lower_name = raw_name.lower()

            # 1. Filter out non-LLM models
            if any(k in lower_name for k in cls.NON_LLM_KEYWORDS):
                return None

            # 2. Extract Parameter Size (Support decimals e.g. 1.5B, 3.8B, MoE e.g. 8x7B)
            params_b = cls._extract_parameter_count(lower_name)
            if params_b <= 0.0 or params_b > 2000.0:
                return None

            # 3. Classify Model Category
            category = cls._classify_category(lower_name, params_b)

            if category == ModelCategory.REASONING:
                reasoning_score = 9
                coding_score = 8
                general_score = 8
            elif category == ModelCategory.CODING:
                coding_score = 10
                reasoning_score = 8
                general_score = 8
            elif category == ModelCategory.VISION:
                coding_score = 7
                reasoning_score = 8
                general_score = 8
            elif params_b <= 3.5:
                coding_score = 6
                reasoning_score = 6
                general_score = 7
            else:
                coding_score = 8
                reasoning_score = 8
                general_score = 9

            # Multilingual score estimate
            if any(x in lower_name for x in ["qwen", "llama-3", "llama3", "deepseek"]):
                multi_stars = 5
            elif any(x in lower_name for x in ["mistral", "gemma", "phi"]):
                multi_stars = 4
            else:
                multi_stars = 3

            # Extract or infer release year (guaranteed valid integer year)
            last_modified = item.get('lastModified', '') or item.get('last_modified', '')
            last_modified_iso = str(last_modified) if last_modified else None
            release_year = cls._infer_release_year(raw_name, repo_id, last_modified_iso)

            UNCENSORED_KEYWORDS = ["uncensored", "abliterated", "unfiltered", "raw", "nsfw", "unleashed"]
            lower_repo = repo_id.lower()
            is_uncensored = any(kw in lower_repo for kw in UNCENSORED_KEYWORDS)

            # MoE detection and active parameter calculation
            is_moe = False
            active_params_b = None

            # Check for MoE patterns in name
            moe_pattern = re.search(r'(\d+)\s*x\s*(\d+(?:\.\d+)?)\s*[bB]', raw_name, re.IGNORECASE)
            if moe_pattern:
                is_moe = True
                experts = int(moe_pattern.group(1))
                expert_size = float(moe_pattern.group(2))
                # Active params = typically 2 experts active out of N (router selects top-2)
                active_params_b = round(expert_size * min(2, experts) + expert_size * 0.1, 1)  # 2 active experts + shared layers ~10%

            # Also detect MoE from known model names
            moe_keywords = ['moe', 'mixture', 'a3b', 'a14b', 'a22b']  # e.g., Qwen3-35B-A3B means 3B active
            if any(kw in lower_repo for kw in moe_keywords) and not is_moe:
                is_moe = True
                # Try to extract active params from 'A{X}B' pattern
                active_match = re.search(r'a(\d+(?:\.\d+)?)b', lower_repo, re.IGNORECASE)
                if active_match:
                    active_params_b = float(active_match.group(1))

            # 4. Clean display name
            clean_name = raw_name
            for rem in ["-GGUF", "-gguf", "_gguf", ".gguf", "-Instruct", "-instruct", "-Chat", "-chat"]:
                clean_name = clean_name.replace(rem, "")
            clean_name = clean_name.replace("_", " ").replace("-", " ").strip()

            # 5. Dynamic Quantization Footprint Calculation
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
                    description="Standard 4-bit quantization",
                ),
                "Q5_K_M": QuantProfile(
                    "Q5_K_M",
                    file_size_gb=q5_size,
                    min_vram_gb_4k=round(q5_size + 0.9, 1),
                    min_vram_gb_8k=round(q5_size + 1.8, 1),
                    min_ram_gb_cpu=round((q5_size * 1.35) + 1.3, 1),
                    quality_score=9,
                    description="High-quality 5-bit quantization",
                ),
                "Q8_0": QuantProfile(
                    "Q8_0",
                    file_size_gb=q8_size,
                    min_vram_gb_4k=round(q8_size + 1.2, 1),
                    min_vram_gb_8k=round(q8_size + 2.2, 1),
                    min_ram_gb_cpu=round((q8_size * 1.4) + 1.5, 1),
                    quality_score=10,
                    description="Maximum fidelity 8-bit quantization",
                ),
            }

            ollama_tag = cls._guess_ollama_tag(lower_name, params_b)

            downloads = int(item.get("downloads") or 0)
            likes = int(item.get("likes") or 0)
            tags = item.get("tags") or []
            created_at_iso = item.get("createdAt")

            return AIModel(
                id=f"hf-{repo_id.replace('/', '-').lower()}",
                name=clean_name if clean_name else raw_name,
                author=author,
                category=category,
                parameters_b=params_b,
                description=f"Trending model from {author} on Hugging Face (~{params_b}B parameters).",
                multilingual_score=multi_stars,
                coding_score=coding_score,
                reasoning_score=reasoning_score,
                general_score=general_score,
                ollama_name=ollama_tag,
                ollama_run_cmd=f"ollama run {ollama_tag}",
                lm_studio_search=raw_name,
                huggingface_repo=repo_id,
                quant_profiles=quant_profiles,
                default_quant="Q4_K_M",
                strengths=["Live Hugging Face", "GGUF Compatible", f"{params_b}B Parameters"],
                recommended_min_vram=round(q4_size + 0.8, 1),
                recommended_min_ram=round((q4_size * 1.35) + 1.2, 1),
                release_year=release_year,
                is_moe=is_moe,
                active_params_b=active_params_b,
                is_uncensored=is_uncensored,
                last_modified_iso=last_modified_iso,
                created_at_iso=created_at_iso,
                downloads=downloads,
                likes=likes,
                tags=tags,
            )
        except Exception:
            return None

    @staticmethod
    def _infer_release_year(name: str, repo_id: str = "", last_modified: Optional[str] = None) -> int:
        """Determines release year from API timestamp, model name, or family heuristics. Always returns a valid int."""
        # 1. Try ISO date from API
        if last_modified and len(str(last_modified)) >= 4:
            try:
                yr = int(str(last_modified)[:4])
                if 2020 <= yr <= 2030:
                    return yr
            except (ValueError, TypeError):
                pass

        combined = f"{name} {repo_id}".lower()

        # 2. Check for explicit 4-digit years in name (2023 - 2026)
        yr_match = re.search(r'\b(202[3-6])\b', combined)
        if yr_match:
            return int(yr_match.group(1))

        # 3. Model family heuristics
        if any(x in combined for x in ["deepseek-r1", "deepseek r1", "deepseek-v3", "deepseek v3", "r1-distill", "phi-4", "qwen3", "qwen-3", "smollm2", "gemma-3", "o1-"]):
            return 2025
        elif any(x in combined for x in ["llama-3.3", "llama-3.2", "llama-3.1", "llama 3.3", "llama 3.2", "llama 3.1", "llama-3", "llama 3", "qwen-2.5", "qwen 2.5", "qwen2.5", "gemma-2", "gemma 2", "phi-3.5", "phi 3.5", "phi-3", "phi 3", "mistral-nemo", "minicpm-v", "command-r", "nemotron", "starcoder2", "exaone"]):
            return 2024
        elif any(x in combined for x in ["llama-2", "llama 2", "mistral-7b", "mistral 7b", "zephyr", "vicuna", "yi-34b", "yi-6b", "solar-10.7b"]):
            return 2023

        # 4. Default fallback: 2024 for modern open-weights catalog
        return 2024

    @staticmethod
    def _extract_parameter_count(name: str) -> float:
        """Extracts parameter size in billions, handling MoE, decimals, and special models."""
        try:
            moe_match = re.search(r"(\d+)\s*x\s*(\d+(?:\.\d+)?)\s*b\b", name)
            if moe_match:
                experts = float(moe_match.group(1))
                exp_size = float(moe_match.group(2))
                return round(experts * exp_size * 0.7, 1)

            param_match = re.search(r"(\d+(?:\.\d+)?)\s*b\b", name)
            if param_match:
                return float(param_match.group(1))

            if "phi-4" in name or "phi4" in name:
                return 14.0
            if "phi-3.5-mini" in name or "phi-3-mini" in name:
                return 3.8
            if "nemo" in name and "12" in name:
                return 12.2
            if "llama-3.2-1" in name or "llama-3-1" in name:
                return 1.2
            if "llama-3.2-3" in name or "llama-3-3" in name:
                return 3.2
            if "llama-3.1-8" in name or "llama-3-8" in name:
                return 8.0
            if "llama-3.3-70" in name or "llama-3-70" in name:
                return 70.6

            standalone_match = re.search(r"[-_](\d+)[-_]", name)
            if standalone_match:
                val = int(standalone_match.group(1))
                if val in [1, 2, 3, 7, 8, 9, 11, 12, 14, 16, 24, 27, 32, 34, 70, 72]:
                    return float(val)

            return 7.0
        except Exception:
            return 7.0

    @staticmethod
    def _classify_category(name: str, params_b: float) -> ModelCategory:
        if any(x in name for x in ["r1", "reasoning", "thinking", "cot", "phi-4", "o1", "math", "logic"]):
            return ModelCategory.REASONING
        if any(x in name for x in ["coder", "code", "dev", "starcoder", "sql", "wizardcoder"]):
            return ModelCategory.CODING
        if any(x in name for x in ["vision", "vl", "minicpm-v", "moondream", "visual", "multimodal"]):
            return ModelCategory.VISION
        if params_b <= 3.5:
            return ModelCategory.LIGHTWEIGHT
        return ModelCategory.GENERAL

    @staticmethod
    def _guess_ollama_tag(name: str, params_b: float) -> str:
        if "llama-3.2" in name or "llama3.2" in name:
            return f"llama3.2:{int(params_b)}b" if params_b in [1, 3] else "llama3.2"
        if "llama-3.1" in name or "llama3.1" in name:
            return f"llama3.1:{int(params_b)}b" if params_b in [8, 70] else "llama3.1"
        if "llama-3.3" in name or "llama3.3" in name:
            return "llama3.3:70b"
        if "qwen2.5-coder" in name or "qwen-2.5-coder" in name:
            return f"qwen2.5-coder:{int(params_b)}b"
        if "qwen2.5" in name or "qwen-2.5" in name:
            return f"qwen2.5:{int(params_b)}b"
        if "deepseek-r1" in name or "deepseek_r1" in name:
            return f"deepseek-r1:{int(params_b)}b" if params_b in [1.5, 7, 8, 14, 32, 70] else "deepseek-r1"
        if "phi-4" in name or "phi4" in name:
            return "phi4"
        if "gemma-2" in name or "gemma2" in name:
            return f"gemma2:{int(params_b)}b" if params_b in [2, 9, 27] else "gemma2"
        if "mistral" in name and "nemo" in name:
            return "mistral-nemo"
        if "minicpm-v" in name:
            return "minicpm-v"

        clean = re.sub(r"[^a-zA-Z0-9\.\:\-]", "", name.replace("-gguf", ""))
        return clean[:24] if clean else f"model:{int(params_b)}b"

    @classmethod
    def _merge_with_builtins(cls, discovered: List[AIModel]) -> List[AIModel]:
        merged_dict: Dict[str, AIModel] = {}
        seen_keys = set()
        discovered_map = {d.huggingface_repo.lower(): d for d in discovered if d}

        for m in MODEL_CATALOG:
            norm_name = re.sub(r"[^a-zA-Z0-9]", "", m.name.lower())
            repo_key = m.huggingface_repo.lower()

            # Enrich built-in catalog model with live Hugging Face stats
            if repo_key in discovered_map:
                disc = discovered_map[repo_key]
                if disc.downloads > 0:
                    m.downloads = disc.downloads
                if disc.likes > 0:
                    m.likes = disc.likes
                if disc.last_modified_iso:
                    m.last_modified_iso = disc.last_modified_iso
                if disc.tags:
                    m.tags = disc.tags

            merged_dict[m.id] = m
            seen_keys.add(norm_name)
            seen_keys.add(repo_key)

        for d in discovered:
            if not d:
                continue
            norm_name = re.sub(r"[^a-zA-Z0-9]", "", d.name.lower())
            repo_key = d.huggingface_repo.lower()

            if norm_name not in seen_keys and repo_key not in seen_keys and d.id not in merged_dict:
                merged_dict[d.id] = d
                seen_keys.add(norm_name)
                seen_keys.add(repo_key)

        return list(merged_dict.values())

    @classmethod
    def _save_to_cache(cls, models: List[AIModel], ts: str = None):
        if ts is None:
            ts = datetime.now().isoformat()
        cache_path = get_cache_file_path()
        try:
            data = {
                "last_updated": ts,
                "model_count": len(models),
                "models": [cls._model_to_dict(m) for m in models if m is not None],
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
            "multilingual_score": m.multilingual_score,
            "coding_score": m.coding_score,
            "reasoning_score": m.reasoning_score,
            "general_score": m.general_score,
            "ollama_name": m.ollama_name,
            "ollama_run_cmd": m.ollama_run_cmd,
            "lm_studio_search": m.lm_studio_search,
            "huggingface_repo": m.huggingface_repo,
            "default_quant": m.default_quant,
            "strengths": m.strengths,
            "release_year": m.release_year,
            "is_moe": m.is_moe,
            "active_params_b": m.active_params_b,
            "is_uncensored": m.is_uncensored,
            "last_modified_iso": m.last_modified_iso,
            "created_at_iso": m.created_at_iso,
            "downloads": m.downloads,
            "likes": m.likes,
            "tags": m.tags,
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
                    file_size_gb=float(q_data.get("file_size_gb", 4.0)),
                    min_vram_gb_4k=float(q_data.get("min_vram_gb_4k", 5.0)),
                    min_vram_gb_8k=float(q_data.get("min_vram_gb_8k", 6.0)),
                    min_ram_gb_cpu=float(q_data.get("min_ram_gb_cpu", 8.0)),
                    quality_score=int(q_data.get("quality_score", 8)),
                    description=q_data.get("description", ""),
                )

            year = int(d.get("release_year") or cls._infer_release_year(d.get("name", ""), d.get("huggingface_repo", "")))
            mod_iso = d.get("last_modified_iso") or f"{year}-01-15T00:00:00.000Z"

            return AIModel(
                id=d["id"],
                name=d["name"],
                author=d["author"],
                category=category,
                parameters_b=float(d.get("parameters_b", 7.0)),
                description=d.get("description", ""),
                multilingual_score=int(d.get("multilingual_score") or d.get("turkish_support") or 4),
                coding_score=int(d.get("coding_score", 8)),
                reasoning_score=int(d.get("reasoning_score", 8)),
                general_score=int(d.get("general_score", 8)),
                ollama_name=d.get("ollama_name", ""),
                ollama_run_cmd=d.get("ollama_run_cmd", ""),
                lm_studio_search=d.get("lm_studio_search", ""),
                huggingface_repo=d.get("huggingface_repo", ""),
                quant_profiles=quants,
                default_quant=d.get("default_quant", "Q4_K_M"),
                strengths=d.get("strengths", []),
                release_year=year,
                is_moe=d.get("is_moe", False),
                active_params_b=d.get("active_params_b"),
                is_uncensored=d.get("is_uncensored", False),
                last_modified_iso=mod_iso,
                created_at_iso=d.get("created_at_iso"),
                downloads=int(d.get("downloads", 0)),
                likes=int(d.get("likes", 0)),
                tags=d.get("tags", []),
            )
        except Exception:
            return None


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    print("Testing Hugging Face API sync...")
    models, status, ts = OnlineModelSync.fetch_latest_models()
    print(f"Status: {status}")
    print(f"Timestamp: {ts}")
    print(f"Total Models Synced: {len(models)}")
