"""
Model Database Module for LocalAI Advisor
Contains curated metadata, parameter profiles, quantizations, memory requirements,
and deployment commands for state-of-the-art open-weights LLMs.
"""

from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional
from enum import Enum


class ModelCategory(Enum):
    GENERAL = "General Chat & Assistant"
    REASONING = "Deep Reasoning & Math (R1 / Phi)"
    CODING = "Coding & Software Engineering"
    VISION = "Vision & Multimodal"
    LIGHTWEIGHT = "Ultra Lightweight & Fast"


class InferenceMode(Enum):
    FULL_VRAM = "100% GPU VRAM (Lightning Fast)"
    PARTIAL_OFFLOAD = "Hybrid (GPU + System RAM)"
    CPU_ONLY = "Pure CPU / AVX2 (Optimized)"


@dataclass
class QuantProfile:
    quant_name: str          # e.g. "Q4_K_M", "Q5_K_M", "Q8_0", "FP16"
    file_size_gb: float      # Disk footprint
    min_vram_gb_4k: float    # VRAM needed for 4k context
    min_vram_gb_8k: float    # VRAM needed for 8k context
    min_ram_gb_cpu: float    # RAM needed for pure CPU run
    quality_score: int       # 1-10 (retention of full fp16 capability)
    description: str


@dataclass
class AIModel:
    id: str
    name: str
    author: str
    category: ModelCategory
    parameters_b: float
    description: str
    multilingual_score: int  # 1 - 5 stars
    coding_score: int        # 1 - 10
    reasoning_score: int     # 1 - 10
    general_score: int       # 1 - 10
    ollama_name: str
    ollama_run_cmd: str
    lm_studio_search: str
    huggingface_repo: str
    quant_profiles: Dict[str, QuantProfile]
    default_quant: str = "Q4_K_M"
    strengths: List[str] = field(default_factory=list)
    recommended_min_vram: float = 4.0
    recommended_min_ram: float = 8.0
    release_year: Optional[int] = 2024
    is_moe: bool = False
    active_params_b: Optional[float] = None
    is_uncensored: bool = False
    last_modified_iso: Optional[str] = None
    created_at_iso: Optional[str] = None
    downloads: int = 0
    likes: int = 0
    tags: List[str] = field(default_factory=list)

    # Backwards compatibility alias for Turkish star rating
    @property
    def turkish_support(self) -> int:
        return self.multilingual_score

    def get_quant(self, name: Optional[str] = None) -> QuantProfile:
        q_name = name or self.default_quant
        if q_name in self.quant_profiles:
            return self.quant_profiles[q_name]
        return list(self.quant_profiles.values())[0]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "author": self.author,
            "category": self.category.value,
            "parameters_b": self.parameters_b,
            "description": self.description,
            "multilingual_score": self.multilingual_score,
            "coding_score": self.coding_score,
            "reasoning_score": self.reasoning_score,
            "general_score": self.general_score,
            "ollama_name": self.ollama_name,
            "ollama_run_cmd": self.ollama_run_cmd,
            "lm_studio_search": self.lm_studio_search,
            "huggingface_repo": self.huggingface_repo,
            "strengths": self.strengths,
            "default_quant": self.default_quant,
            "release_year": self.release_year,
            "is_moe": self.is_moe,
            "active_params_b": self.active_params_b,
            "is_uncensored": self.is_uncensored,
            "last_modified_iso": self.last_modified_iso,
            "created_at_iso": self.created_at_iso,
            "downloads": self.downloads,
            "likes": self.likes,
            "tags": self.tags,
        }

# Curated catalog of leading open-weights models
MODEL_CATALOG: List[AIModel] = [
    # ---------------- 1B - 3B Ultra Lightweight & Fast ----------------
    AIModel(
        id="llama-3.2-1b",
        name="Llama 3.2 1B",
        author="Meta",
        category=ModelCategory.LIGHTWEIGHT,
        parameters_b=1.2,
        description="Meta's ultra-lightweight and lightning fast model. Delivers 40+ tok/s even on budget hardware and pure CPU.",
        multilingual_score=3,
        coding_score=5,
        reasoning_score=5,
        general_score=6,
        ollama_name="llama3.2:1b",
        ollama_run_cmd="ollama run llama3.2:1b",
        lm_studio_search="meta-llama-3.2-1b-instruct-gguf",
        huggingface_repo="bartowski/Llama-3.2-1B-Instruct-GGUF",
        strengths=["Ultra low RAM usage", "Instant latency", "Smooth on pure CPU"],
        recommended_min_vram=2.0,
        recommended_min_ram=4.0,
        quant_profiles={
            "Q4_K_M": QuantProfile("Q4_K_M", 0.8, 1.3, 1.6, 2.5, 7, "Ultra-light 4-bit quantization"),
            "Q8_0": QuantProfile("Q8_0", 1.4, 1.9, 2.3, 3.5, 9, "Near-lossless 8-bit quantization"),
        },
        default_quant="Q4_K_M",
        last_modified_iso="2024-09-25T14:00:00.000Z",
        downloads=850000,
        likes=1200,
        release_year=2024,
    ),
    AIModel(
        id="llama-3.2-3b",
        name="Llama 3.2 3B",
        author="Meta",
        category=ModelCategory.LIGHTWEIGHT,
        parameters_b=3.2,
        description="Remarkably intelligent for its size. Rivals older 8B models in summarization, everyday chat, and general knowledge.",
        multilingual_score=4,
        coding_score=6,
        reasoning_score=7,
        general_score=8,
        ollama_name="llama3.2:3b",
        ollama_run_cmd="ollama run llama3.2:3b",
        lm_studio_search="meta-llama-3.2-3b-instruct-gguf",
        huggingface_repo="bartowski/Llama-3.2-3B-Instruct-GGUF",
        strengths=["Superb size-to-intelligence ratio", "Low VRAM requirement", "Great multilingual fluency"],
        recommended_min_vram=3.0,
        recommended_min_ram=6.0,
        quant_profiles={
            "Q4_K_M": QuantProfile("Q4_K_M", 2.0, 2.7, 3.2, 4.5, 8, "4-bit quantization (3GB VRAM is plenty)"),
            "Q5_K_M": QuantProfile("Q5_K_M", 2.3, 3.1, 3.6, 5.0, 9, "5-bit high-quality profile"),
            "Q8_0": QuantProfile("Q8_0", 3.4, 4.2, 4.8, 6.5, 10, "Maximum quality 8-bit profile"),
        },
        default_quant="Q4_K_M",
        last_modified_iso="2024-09-25T14:00:00.000Z",
        downloads=1450000,
        likes=2100,
        release_year=2024,
    ),
    AIModel(
        id="qwen-2.5-3b",
        name="Qwen 2.5 3B",
        author="Alibaba",
        category=ModelCategory.LIGHTWEIGHT,
        parameters_b=3.1,
        description="Alibaba's premier compact model with extraordinary multilingual fluency, coding acumen, and structured output abilities.",
        multilingual_score=5,
        coding_score=7,
        reasoning_score=7,
        general_score=8,
        ollama_name="qwen2.5:3b",
        ollama_run_cmd="ollama run qwen2.5:3b",
        lm_studio_search="qwen2.5-3b-instruct-gguf",
        huggingface_repo="Qwen/Qwen2.5-3B-Instruct-GGUF",
        strengths=["Top-tier multilingual mastery", "High coding success", "Long context window"],
        recommended_min_vram=3.0,
        recommended_min_ram=6.0,
        quant_profiles={
            "Q4_K_M": QuantProfile("Q4_K_M", 2.0, 2.8, 3.4, 4.8, 8, "Balanced 4-bit profile"),
            "Q5_K_M": QuantProfile("Q5_K_M", 2.4, 3.2, 3.8, 5.2, 9, "Rich 5-bit profile"),
            "Q8_0": QuantProfile("Q8_0", 3.4, 4.3, 5.0, 6.8, 10, "Full precision 8-bit"),
        },
        default_quant="Q4_K_M",
        last_modified_iso="2024-09-19T10:00:00.000Z",
        downloads=920000,
        likes=1400,
        release_year=2024,
    ),
    AIModel(
        id="deepseek-r1-distill-qwen-1.5b",
        name="DeepSeek R1 Distill Qwen 1.5B",
        author="DeepSeek AI",
        category=ModelCategory.REASONING,
        parameters_b=1.8,
        description="Miniature reasoning champion distilled with DeepSeek-R1 logic. Produces step-by-step chain of thought (<think>) for puzzles & math.",
        multilingual_score=3,
        coding_score=6,
        reasoning_score=8,
        general_score=6,
        ollama_name="deepseek-r1:1.5b",
        ollama_run_cmd="ollama run deepseek-r1:1.5b",
        lm_studio_search="deepseek-r1-distill-qwen-1.5b-gguf",
        huggingface_repo="bartowski/DeepSeek-R1-Distill-Qwen-1.5B-GGUF",
        strengths=["Chain of Thought (CoT)", "Math & Logic reasoning", "Ultra lightweight"],
        recommended_min_vram=2.0,
        recommended_min_ram=4.5,
        quant_profiles={
            "Q4_K_M": QuantProfile("Q4_K_M", 1.2, 1.8, 2.3, 3.5, 8, "Fast 4-bit reasoning"),
            "Q8_0": QuantProfile("Q8_0", 1.9, 2.6, 3.1, 4.5, 10, "High precision 8-bit"),
        },
        default_quant="Q4_K_M",
        last_modified_iso="2025-01-20T08:00:00.000Z",
        downloads=2100000,
        likes=3400,
        release_year=2025,
    ),
    AIModel(
        id="gemma-2-2b",
        name="Gemma 2 2B",
        author="Google",
        category=ModelCategory.LIGHTWEIGHT,
        parameters_b=2.6,
        description="Google's highly optimized, safe, and articulate compact language model built on Gemini research.",
        multilingual_score=3,
        coding_score=5,
        reasoning_score=6,
        general_score=7,
        ollama_name="gemma2:2b",
        ollama_run_cmd="ollama run gemma2:2b",
        lm_studio_search="gemma-2-2b-it-gguf",
        huggingface_repo="bartowski/gemma-2-2b-it-GGUF",
        strengths=["Google engineering", "Fast response time", "Low memory footprint"],
        recommended_min_vram=2.5,
        recommended_min_ram=5.0,
        quant_profiles={
            "Q4_K_M": QuantProfile("Q4_K_M", 1.7, 2.4, 2.9, 4.0, 8, "4-bit profile"),
            "Q8_0": QuantProfile("Q8_0", 2.8, 3.6, 4.2, 5.5, 10, "8-bit profile"),
        },
        default_quant="Q4_K_M",
        last_modified_iso="2024-06-27T12:00:00.000Z",
        downloads=1100000,
        likes=1600,
        release_year=2024,
    ),

    # ---------------- 7B - 9B Standard / Sweet Spot (Best Overall) ----------------
    AIModel(
        id="llama-3.1-8b",
        name="Llama 3.1 8B",
        author="Meta",
        category=ModelCategory.GENERAL,
        parameters_b=8.0,
        description="The gold standard of open source AI. 128k context window, versatile knowledge base, and strong reasoning capabilities.",
        multilingual_score=4,
        coding_score=8,
        reasoning_score=8,
        general_score=9,
        ollama_name="llama3.1:8b",
        ollama_run_cmd="ollama run llama3.1:8b",
        lm_studio_search="meta-llama-3.1-8b-instruct-gguf",
        huggingface_repo="bartowski/Meta-Llama-3.1-8B-Instruct-GGUF",
        strengths=["128k Context Window", "Universal knowledge", "Vast ecosystem compatibility"],
        recommended_min_vram=5.8,
        recommended_min_ram=12.0,
        quant_profiles={
            "Q4_K_M": QuantProfile("Q4_K_M", 4.9, 5.8, 6.7, 9.5, 8, "Popular Q4 (ideal for 6GB+ VRAM)"),
            "Q5_K_M": QuantProfile("Q5_K_M", 5.7, 6.6, 7.6, 11.0, 9, "Sweet spot for 8GB VRAM"),
            "Q8_0": QuantProfile("Q8_0", 8.5, 9.6, 11.0, 15.0, 10, "Zero loss for 12GB+ GPUs"),
        },
        default_quant="Q4_K_M",
        last_modified_iso="2024-07-23T15:00:00.000Z",
        downloads=4500000,
        likes=5800,
        release_year=2024,
    ),
    AIModel(
        id="qwen-2.5-7b",
        name="Qwen 2.5 7B",
        author="Alibaba",
        category=ModelCategory.GENERAL,
        parameters_b=7.6,
        description="Exceptional 7B model matching and often exceeding Llama 3.1 8B across math, coding, and multilingual benchmarks.",
        multilingual_score=5,
        coding_score=9,
        reasoning_score=8,
        general_score=9,
        ollama_name="qwen2.5:7b",
        ollama_run_cmd="ollama run qwen2.5:7b",
        lm_studio_search="qwen2.5-7b-instruct-gguf",
        huggingface_repo="Qwen/Qwen2.5-7B-Instruct-GGUF",
        strengths=["#1 in Multilingual capability", "Superior coding", "128k Context Window"],
        recommended_min_vram=5.5,
        recommended_min_ram=12.0,
        quant_profiles={
            "Q4_K_M": QuantProfile("Q4_K_M", 4.7, 5.6, 6.5, 9.0, 8, "Best balanced 4-bit"),
            "Q5_K_M": QuantProfile("Q5_K_M", 5.4, 6.3, 7.3, 10.5, 9, "High quality 5-bit"),
            "Q8_0": QuantProfile("Q8_0", 8.1, 9.2, 10.5, 14.5, 10, "Maximum fidelity 8-bit"),
        },
        default_quant="Q4_K_M",
        last_modified_iso="2024-09-19T10:00:00.000Z",
        downloads=3200000,
        likes=4900,
        release_year=2024,
    ),
    AIModel(
        id="deepseek-r1-distill-qwen-7b",
        name="DeepSeek R1 Distill Qwen 7B",
        author="DeepSeek AI",
        category=ModelCategory.REASONING,
        parameters_b=7.6,
        description="DeepSeek-R1 deep reasoning distilled onto Qwen 2.5 7B. Unmatched in step-by-step mathematical proofs, logic, and coding algorithms.",
        multilingual_score=4,
        coding_score=9,
        reasoning_score=10,
        general_score=8,
        ollama_name="deepseek-r1:7b",
        ollama_run_cmd="ollama run deepseek-r1:7b",
        lm_studio_search="deepseek-r1-distill-qwen-7b-gguf",
        huggingface_repo="bartowski/DeepSeek-R1-Distill-Qwen-7B-GGUF",
        strengths=["Frontier reasoning (CoT)", "Math & Problem solving", "Complex code algorithms"],
        recommended_min_vram=5.5,
        recommended_min_ram=12.0,
        quant_profiles={
            "Q4_K_M": QuantProfile("Q4_K_M", 4.7, 5.6, 6.6, 9.0, 8, "Fast 4-bit reasoning"),
            "Q5_K_M": QuantProfile("Q5_K_M", 5.4, 6.4, 7.4, 10.5, 9, "Deep reasoning 5-bit"),
            "Q8_0": QuantProfile("Q8_0", 8.1, 9.3, 10.6, 14.5, 10, "Maximum precision 8-bit"),
        },
        default_quant="Q4_K_M",
        last_modified_iso="2025-01-20T08:00:00.000Z",
        downloads=3900000,
        likes=5200,
        release_year=2025,
    ),
    AIModel(
        id="deepseek-r1-distill-llama-8b",
        name="DeepSeek R1 Distill Llama 8B",
        author="DeepSeek AI",
        category=ModelCategory.REASONING,
        parameters_b=8.0,
        description="DeepSeek-R1 reasoning distilled onto Llama 3.1 8B. Outstanding philosophical reasoning, logic, and English analytical tasks.",
        multilingual_score=4,
        coding_score=8,
        reasoning_score=9,
        general_score=8,
        ollama_name="deepseek-r1:8b",
        ollama_run_cmd="ollama run deepseek-r1:8b",
        lm_studio_search="deepseek-r1-distill-llama-8b-gguf",
        huggingface_repo="bartowski/DeepSeek-R1-Distill-Llama-8B-GGUF",
        strengths=["Llama architecture + R1 CoT", "Strong English reasoning", "Fast inference"],
        recommended_min_vram=5.8,
        recommended_min_ram=12.0,
        quant_profiles={
            "Q4_K_M": QuantProfile("Q4_K_M", 4.9, 5.8, 6.7, 9.5, 8, "4-bit profile"),
            "Q5_K_M": QuantProfile("Q5_K_M", 5.7, 6.6, 7.6, 11.0, 9, "5-bit profile"),
            "Q8_0": QuantProfile("Q8_0", 8.5, 9.6, 11.0, 15.0, 10, "8-bit profile"),
        },
        default_quant="Q4_K_M",
        last_modified_iso="2025-01-20T08:00:00.000Z",
        downloads=2800000,
        likes=4100,
        release_year=2025,
    ),
    AIModel(
        id="qwen-2.5-coder-7b",
        name="Qwen 2.5 Coder 7B",
        author="Alibaba",
        category=ModelCategory.CODING,
        parameters_b=7.6,
        description="The finest local 7B coding model available. Produces clean, accurate code in Python, JS, C++, Rust, Go, SQL, and dozens of languages.",
        multilingual_score=4,
        coding_score=10,
        reasoning_score=8,
        general_score=8,
        ollama_name="qwen2.5-coder:7b",
        ollama_run_cmd="ollama run qwen2.5-coder:7b",
        lm_studio_search="qwen2.5-coder-7b-instruct-gguf",
        huggingface_repo="Qwen/Qwen2.5-Coder-7B-Instruct-GGUF",
        strengths=["#1 for software developers", "Debugging & Refactoring", "Test generation"],
        recommended_min_vram=5.5,
        recommended_min_ram=12.0,
        quant_profiles={
            "Q4_K_M": QuantProfile("Q4_K_M", 4.7, 5.6, 6.5, 9.0, 8, "Fast code assistant"),
            "Q5_K_M": QuantProfile("Q5_K_M", 5.4, 6.3, 7.3, 10.5, 9, "Accurate syntax 5-bit"),
            "Q8_0": QuantProfile("Q8_0", 8.1, 9.2, 10.5, 14.5, 10, "Professional 8-bit"),
        },
        default_quant="Q4_K_M",
        last_modified_iso="2024-11-12T11:00:00.000Z",
        downloads=2400000,
        likes=3600,
        release_year=2024,
    ),
    AIModel(
        id="gemma-2-9b",
        name="Gemma 2 9B",
        author="Google",
        category=ModelCategory.GENERAL,
        parameters_b=9.2,
        description="Google's flagship 9B model. Architectural innovations allow it to rival 13B-14B models in comprehension and prose generation.",
        multilingual_score=4,
        coding_score=8,
        reasoning_score=8,
        general_score=9,
        ollama_name="gemma2:9b",
        ollama_run_cmd="ollama run gemma2:9b",
        lm_studio_search="gemma-2-9b-it-gguf",
        huggingface_repo="bartowski/gemma-2-9b-it-GGUF",
        strengths=["Google engineering", "Polished prose generation", "High intelligence score"],
        recommended_min_vram=6.5,
        recommended_min_ram=14.0,
        quant_profiles={
            "Q4_K_M": QuantProfile("Q4_K_M", 5.6, 6.6, 7.8, 10.5, 8, "4-bit (smooth on 8GB VRAM)"),
            "Q5_K_M": QuantProfile("Q5_K_M", 6.5, 7.6, 8.9, 12.0, 9, "5-bit profile"),
            "Q8_0": QuantProfile("Q8_0", 9.8, 11.2, 12.8, 17.0, 10, "8-bit profile"),
        },
        default_quant="Q4_K_M",
        last_modified_iso="2024-06-27T12:00:00.000Z",
        downloads=1800000,
        likes=2900,
        release_year=2024,
    ),

    # ---------------- 14B - 32B High-End / Deep Reasoning ----------------
    AIModel(
        id="qwen-2.5-14b",
        name="Qwen 2.5 14B",
        author="Alibaba",
        category=ModelCategory.GENERAL,
        parameters_b=14.7,
        description="The ultimate choice for 12GB-16GB GPUs. Beats previous-generation 70B models in reasoning, deep analysis, and linguistic nuances.",
        multilingual_score=5,
        coding_score=9,
        reasoning_score=9,
        general_score=10,
        ollama_name="qwen2.5:14b",
        ollama_run_cmd="ollama run qwen2.5:14b",
        lm_studio_search="qwen2.5-14b-instruct-gguf",
        huggingface_repo="Qwen/Qwen2.5-14B-Instruct-GGUF",
        strengths=["Superior comprehension", "Massive knowledge base", "Flawless multilingual output"],
        recommended_min_vram=10.0,
        recommended_min_ram=20.0,
        quant_profiles={
            "Q4_K_M": QuantProfile("Q4_K_M", 9.0, 10.2, 11.8, 16.0, 8, "Great for 12GB VRAM"),
            "Q5_K_M": QuantProfile("Q5_K_M", 10.4, 11.8, 13.5, 18.5, 9, "Ideal for 16GB VRAM"),
            "Q8_0": QuantProfile("Q8_0", 15.6, 17.2, 19.5, 26.0, 10, "For 24GB VRAM"),
        },
        default_quant="Q4_K_M",
        last_modified_iso="2024-09-19T10:00:00.000Z",
        downloads=2600000,
        likes=3800,
        release_year=2024,
    ),
    AIModel(
        id="deepseek-r1-distill-qwen-14b",
        name="DeepSeek R1 Distill Qwen 14B",
        author="DeepSeek AI",
        category=ModelCategory.REASONING,
        parameters_b=14.7,
        description="Extraordinary reasoning power at 14B scale. Solves PhD-level STEM, algorithmic puzzles, and complex logic step-by-step.",
        multilingual_score=4,
        coding_score=9,
        reasoning_score=10,
        general_score=9,
        ollama_name="deepseek-r1:14b",
        ollama_run_cmd="ollama run deepseek-r1:14b",
        lm_studio_search="deepseek-r1-distill-qwen-14b-gguf",
        huggingface_repo="bartowski/DeepSeek-R1-Distill-Qwen-14B-GGUF",
        strengths=["Deep chain of thought", "Complex problem solving", "Advanced code verification"],
        recommended_min_vram=10.0,
        recommended_min_ram=20.0,
        quant_profiles={
            "Q4_K_M": QuantProfile("Q4_K_M", 9.0, 10.2, 11.8, 16.0, 8, "Perfect for 12GB VRAM"),
            "Q5_K_M": QuantProfile("Q5_K_M", 10.4, 11.8, 13.5, 18.5, 9, "Ideal for 16GB VRAM"),
            "Q8_0": QuantProfile("Q8_0", 15.6, 17.2, 19.5, 26.0, 10, "24GB VRAM profile"),
        },
        default_quant="Q4_K_M",
        last_modified_iso="2025-01-20T08:00:00.000Z",
        downloads=3100000,
        likes=4700,
        release_year=2025,
    ),
    AIModel(
        id="phi-4-14b",
        name="Phi-4 14B",
        author="Microsoft",
        category=ModelCategory.REASONING,
        parameters_b=14.0,
        description="Microsoft's synthetic-data breakthrough model. Delivers GPT-4 level STEM and math reasoning within an efficient 14B envelope.",
        multilingual_score=4,
        coding_score=9,
        reasoning_score=10,
        general_score=9,
        ollama_name="phi4",
        ollama_run_cmd="ollama run phi4",
        lm_studio_search="microsoft-phi-4-gguf",
        huggingface_repo="bartowski/phi-4-GGUF",
        strengths=["Microsoft flagship reasoning", "STEM & Math leader", "High factuality"],
        recommended_min_vram=9.5,
        recommended_min_ram=19.0,
        quant_profiles={
            "Q4_K_M": QuantProfile("Q4_K_M", 8.8, 9.9, 11.5, 15.5, 8, "Balanced 4-bit"),
            "Q5_K_M": QuantProfile("Q5_K_M", 10.0, 11.4, 13.0, 17.5, 9, "High quality 5-bit"),
            "Q8_0": QuantProfile("Q8_0", 15.0, 16.5, 18.8, 25.0, 10, "Full precision 8-bit"),
        },
        default_quant="Q4_K_M",
        last_modified_iso="2025-01-10T16:00:00.000Z",
        downloads=1600000,
        likes=2700,
        release_year=2025,
    ),
    AIModel(
        id="qwen-2.5-coder-14b",
        name="Qwen 2.5 Coder 14B",
        author="Alibaba",
        category=ModelCategory.CODING,
        parameters_b=14.7,
        description="Heavyweight powerhouse for software developers. Expert at full-repository comprehension, architectural design, and complex refactors.",
        multilingual_score=4,
        coding_score=10,
        reasoning_score=9,
        general_score=8,
        ollama_name="qwen2.5-coder:14b",
        ollama_run_cmd="ollama run qwen2.5-coder:14b",
        lm_studio_search="qwen2.5-coder-14b-instruct-gguf",
        huggingface_repo="Qwen/Qwen2.5-Coder-14B-Instruct-GGUF",
        strengths=["Advanced code generation", "Large codebase analysis", "Multi-language mastery"],
        recommended_min_vram=10.0,
        recommended_min_ram=20.0,
        quant_profiles={
            "Q4_K_M": QuantProfile("Q4_K_M", 9.0, 10.2, 11.8, 16.0, 8, "Great for 12GB VRAM"),
            "Q5_K_M": QuantProfile("Q5_K_M", 10.4, 11.8, 13.5, 18.5, 9, "16GB VRAM profile"),
            "Q8_0": QuantProfile("Q8_0", 15.6, 17.2, 19.5, 26.0, 10, "24GB VRAM profile"),
        },
        default_quant="Q4_K_M",
        last_modified_iso="2024-11-12T11:00:00.000Z",
        downloads=2100000,
        likes=3300,
        release_year=2024,
    ),
    AIModel(
        id="qwen-2.5-32b",
        name="Qwen 2.5 32B",
        author="Alibaba",
        category=ModelCategory.GENERAL,
        parameters_b=32.5,
        description="Frontier intelligence for 24GB GPUs or 32GB+ RAM systems. Outperforms virtually all previous-generation 70B models.",
        multilingual_score=5,
        coding_score=10,
        reasoning_score=10,
        general_score=10,
        ollama_name="qwen2.5:32b",
        ollama_run_cmd="ollama run qwen2.5:32b",
        lm_studio_search="qwen2.5-32b-instruct-gguf",
        huggingface_repo="Qwen/Qwen2.5-32B-Instruct-GGUF",
        strengths=["Award-winning intelligence", "Exceptional reasoning", "Enterprise grade"],
        recommended_min_vram=19.0,
        recommended_min_ram=36.0,
        quant_profiles={
            "Q4_K_M": QuantProfile("Q4_K_M", 19.8, 21.5, 23.5, 32.0, 8, "Great for 24GB VRAM"),
            "Q5_K_M": QuantProfile("Q5_K_M", 23.0, 25.0, 27.5, 38.0, 9, "High VRAM / RAM required"),
        },
        default_quant="Q4_K_M",
        last_modified_iso="2024-09-19T10:00:00.000Z",
        downloads=1900000,
        likes=3100,
        release_year=2024,
    ),
    AIModel(
        id="deepseek-r1-distill-qwen-32b",
        name="DeepSeek R1 Distill Qwen 32B",
        author="DeepSeek AI",
        category=ModelCategory.REASONING,
        parameters_b=32.5,
        description="32B parameter reasoning colossus. Demonstrates OpenAI o1-tier analytical problem solving and verifiable mathematical proofs.",
        multilingual_score=5,
        coding_score=10,
        reasoning_score=10,
        general_score=10,
        ollama_name="deepseek-r1:32b",
        ollama_run_cmd="ollama run deepseek-r1:32b",
        lm_studio_search="deepseek-r1-distill-qwen-32b-gguf",
        huggingface_repo="bartowski/DeepSeek-R1-Distill-Qwen-32B-GGUF",
        strengths=["o1-tier reasoning depth", "Frontier math & coding", "Enterprise analysis"],
        recommended_min_vram=19.0,
        recommended_min_ram=36.0,
        quant_profiles={
            "Q4_K_M": QuantProfile("Q4_K_M", 19.8, 21.5, 23.5, 32.0, 8, "Perfect for 24GB VRAM"),
            "Q5_K_M": QuantProfile("Q5_K_M", 23.0, 25.0, 27.5, 38.0, 9, "Highest reasoning 5-bit"),
        },
        default_quant="Q4_K_M",
        last_modified_iso="2025-01-20T08:00:00.000Z",
        downloads=2300000,
        likes=3900,
        release_year=2025,
    ),

    # ---------------- 70B Enterprise / Workstation ----------------
    AIModel(
        id="llama-3.3-70b",
        name="Llama 3.3 70B",
        author="Meta",
        category=ModelCategory.GENERAL,
        parameters_b=70.6,
        description="Meta's flagship 70B powerhouse. GPT-4 grade general intelligence, creative writing, and comprehensive global knowledge.",
        multilingual_score=5,
        coding_score=10,
        reasoning_score=10,
        general_score=10,
        ollama_name="llama3.3:70b",
        ollama_run_cmd="ollama run llama3.3:70b",
        lm_studio_search="meta-llama-3.3-70b-instruct-gguf",
        huggingface_repo="bartowski/Llama-3.3-70B-Instruct-GGUF",
        strengths=["GPT-4 class capability", "Spectacular prose & analysis", "Industry standard"],
        recommended_min_vram=40.0,
        recommended_min_ram=64.0,
        quant_profiles={
            "Q4_K_M": QuantProfile("Q4_K_M", 42.0, 45.0, 49.0, 64.0, 8, "4-bit (Multi-GPU or 64GB RAM)"),
            "Q5_K_M": QuantProfile("Q5_K_M", 48.0, 52.0, 56.0, 72.0, 9, "5-bit profile"),
        },
        default_quant="Q4_K_M",
        last_modified_iso="2024-12-06T18:00:00.000Z",
        downloads=3800000,
        likes=5600,
        release_year=2024,
    ),

    # ---------------- Vision & Multimodal ----------------
    AIModel(
        id="llama-3.2-vision-11b",
        name="Llama 3.2 Vision 11B",
        author="Meta",
        category=ModelCategory.VISION,
        parameters_b=10.6,
        description="Multimodal model capable of understanding images, interpreting complex charts, diagrams, and optical text extraction.",
        multilingual_score=4,
        coding_score=7,
        reasoning_score=8,
        general_score=9,
        ollama_name="llama3.2-vision:11b",
        ollama_run_cmd="ollama run llama3.2-vision:11b",
        lm_studio_search="llama-3.2-11b-vision-instruct-gguf",
        huggingface_repo="bartowski/Llama-3.2-11B-Vision-Instruct-GGUF",
        strengths=["Image & Screenshot analysis", "Chart & Document reading", "Visual Q&A"],
        recommended_min_vram=8.0,
        recommended_min_ram=16.0,
        quant_profiles={
            "Q4_K_M": QuantProfile("Q4_K_M", 7.8, 8.8, 10.0, 14.0, 8, "Visual model for 8GB+ VRAM"),
            "Q8_0": QuantProfile("Q8_0", 12.0, 13.5, 15.2, 20.0, 10, "High resolution 8-bit"),
        },
        default_quant="Q4_K_M",
        last_modified_iso="2024-09-25T14:00:00.000Z",
        downloads=1400000,
        likes=2200,
        release_year=2024,
    ),
    AIModel(
        id="minicpm-v-2.6",
        name="MiniCPM-V 2.6 (8B)",
        author="OpenBMB",
        category=ModelCategory.VISION,
        parameters_b=8.0,
        description="GPT-4V grade visual perception model for high-resolution images, video frames, and dense document OCR on modest VRAM.",
        multilingual_score=3,
        coding_score=7,
        reasoning_score=8,
        general_score=8,
        ollama_name="minicpm-v",
        ollama_run_cmd="ollama run minicpm-v",
        lm_studio_search="minicpm-v-2_6-gguf",
        huggingface_repo="openbmb/MiniCPM-V-2_6-gguf",
        strengths=["Superior OCR & Document reading", "Low VRAM consumption", "Visual reasoning"],
        recommended_min_vram=6.0,
        recommended_min_ram=12.0,
        quant_profiles={
            "Q4_K_M": QuantProfile("Q4_K_M", 5.5, 6.5, 7.5, 10.0, 8, "Ideal for 6GB+ VRAM"),
            "Q8_0": QuantProfile("Q8_0", 8.8, 9.9, 11.2, 15.0, 10, "High clarity 8-bit"),
        },
        default_quant="Q4_K_M",
        last_modified_iso="2024-08-06T09:00:00.000Z",
        downloads=950000,
        likes=1800,
        release_year=2024,
    ),
]


def get_all_models() -> List[AIModel]:
    return MODEL_CATALOG


def get_model_by_id(model_id: str) -> Optional[AIModel]:
    for m in MODEL_CATALOG:
        if m.id == model_id:
            return m
    return None
