"""
Model Database Module for LocalAI Advisor
Contains metadata, size profiles, quantizations, memory requirements, and download commands for modern open-weights LLMs.
"""

from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional
from enum import Enum


class ModelCategory(Enum):
    GENERAL = "Genel Sohbet & Asistan"
    REASONING = "Derin Mantık & Düşünme (R1 / Phi)"
    CODING = "Kodlama & Yazılım Geliştirme"
    VISION = "Görsel Analiz & Multimodal"
    LIGHTWEIGHT = "Ultra Hafif & Hızlı"


class InferenceMode(Enum):
    FULL_VRAM = "Tam VRAM (Işık Hızı / GPU)"
    PARTIAL_OFFLOAD = "Hibrit GPU + RAM (Dengeli)"
    CPU_ONLY = "Saf CPU + RAM (Optimize)"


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
    turkish_support: int     # 1 - 5 stars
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
            "turkish_support": self.turkish_support,
            "coding_score": self.coding_score,
            "reasoning_score": self.reasoning_score,
            "general_score": self.general_score,
            "ollama_name": self.ollama_name,
            "ollama_run_cmd": self.ollama_run_cmd,
            "lm_studio_search": self.lm_studio_search,
            "huggingface_repo": self.huggingface_repo,
            "strengths": self.strengths,
            "default_quant": self.default_quant,
        }


# Complete catalog of cutting-edge local models
MODEL_CATALOG: List[AIModel] = [
    # ---------------- 1B - 3B Ultra Lightweight & Fast ----------------
    AIModel(
        id="llama-3.2-1b",
        name="Llama 3.2 1B",
        author="Meta",
        category=ModelCategory.LIGHTWEIGHT,
        parameters_b=1.2,
        description="Meta'nın ultra hafif ve şimşek hızında çalışan modeli. Düşük sistemlerde ve saf CPU üzerinde bile 40+ tok/s verir.",
        turkish_support=3,
        coding_score=5,
        reasoning_score=5,
        general_score=6,
        ollama_name="llama3.2:1b",
        ollama_run_cmd="ollama run llama3.2:1b",
        lm_studio_search="meta-llama-3.2-1b-instruct-gguf",
        huggingface_repo="bartowski/Llama-3.2-1B-Instruct-GGUF",
        strengths=["Ultra düşük RAM tüketimi", "Anında yanıt hızı", "Saf CPU'da akıcı"],
        recommended_min_vram=2.0,
        recommended_min_ram=4.0,
        quant_profiles={
            "Q4_K_M": QuantProfile("Q4_K_M", 0.8, 1.3, 1.6, 2.5, 7, "Ultra hafif Q4 kuantizasyon"),
            "Q8_0": QuantProfile("Q8_0", 1.4, 1.9, 2.3, 3.5, 9, "Neredeyse kayıpsız 8-bit kuantizasyon"),
        },
        default_quant="Q4_K_M",
    ),
    AIModel(
        id="llama-3.2-3b",
        name="Llama 3.2 3B",
        author="Meta",
        category=ModelCategory.LIGHTWEIGHT,
        parameters_b=3.2,
        description="Boyutuna göre inanılmaz zeki. Günlük sohbet, özetleme ve basit mantık görevlerinde 8B modellerine yakın performans sunar.",
        turkish_support=4,
        coding_score=6,
        reasoning_score=7,
        general_score=8,
        ollama_name="llama3.2:3b",
        ollama_run_cmd="ollama run llama3.2:3b",
        lm_studio_search="meta-llama-3.2-3b-instruct-gguf",
        huggingface_repo="bartowski/Llama-3.2-3B-Instruct-GGUF",
        strengths=["Harika boyut/zekâ oranı", "Düşük VRAM gereksinimi", "Akıcı Türkçe desteği"],
        recommended_min_vram=3.0,
        recommended_min_ram=6.0,
        quant_profiles={
            "Q4_K_M": QuantProfile("Q4_K_M", 2.0, 2.7, 3.2, 4.5, 8, "4-bit kuantizasyon, 3GB VRAM yeterli"),
            "Q5_K_M": QuantProfile("Q5_K_M", 2.3, 3.1, 3.6, 5.0, 9, "5-bit yüksek kaliteli versiyon"),
            "Q8_0": QuantProfile("Q8_0", 3.4, 4.2, 4.8, 6.5, 10, "Maksimum 3B kalitesi"),
        },
        default_quant="Q4_K_M",
    ),
    AIModel(
        id="qwen-2.5-3b",
        name="Qwen 2.5 3B",
        author="Alibaba",
        category=ModelCategory.LIGHTWEIGHT,
        parameters_b=3.1,
        description="Alibaba'nın çok dilli ve kodlama yeteneği üst seviye kompakt modeli. Türkçe dilbilgisi ve akıl yürütmede 3B sınıfının lideri.",
        turkish_support=4,
        coding_score=7,
        reasoning_score=7,
        general_score=8,
        ollama_name="qwen2.5:3b",
        ollama_run_cmd="ollama run qwen2.5:3b",
        lm_studio_search="qwen2.5-3b-instruct-gguf",
        huggingface_repo="Qwen/Qwen2.5-3B-Instruct-GGUF",
        strengths=["Mükemmel Türkçe", "Yüksek kodlama başarısı", "Geniş bağlam penceresi"],
        recommended_min_vram=3.0,
        recommended_min_ram=6.0,
        quant_profiles={
            "Q4_K_M": QuantProfile("Q4_K_M", 2.0, 2.8, 3.4, 4.8, 8, "Dengeli 4-bit"),
            "Q5_K_M": QuantProfile("Q5_K_M", 2.4, 3.2, 3.8, 5.2, 9, "Zengin 5-bit"),
            "Q8_0": QuantProfile("Q8_0", 3.4, 4.3, 5.0, 6.8, 10, "Tam kalite 8-bit"),
        },
        default_quant="Q4_K_M",
    ),
    AIModel(
        id="deepseek-r1-distill-qwen-1.5b",
        name="DeepSeek R1 Distill Qwen 1.5B",
        author="DeepSeek AI",
        category=ModelCategory.REASONING,
        parameters_b=1.8,
        description="DeepSeek-R1 akıl yürütme tekniğiyle damıtılmış mini zeka. Düşünce zinciri (CoT / <think>) üreterek mantık sorularını çözer.",
        turkish_support=3,
        coding_score=6,
        reasoning_score=8,
        general_score=6,
        ollama_name="deepseek-r1:1.5b",
        ollama_run_cmd="ollama run deepseek-r1:1.5b",
        lm_studio_search="deepseek-r1-distill-qwen-1.5b-gguf",
        huggingface_repo="bartowski/DeepSeek-R1-Distill-Qwen-1.5B-GGUF",
        strengths=["Adım adım düşünme (CoT)", "Matematik ve mantık", "Ultra hafif"],
        recommended_min_vram=2.0,
        recommended_min_ram=4.5,
        quant_profiles={
            "Q4_K_M": QuantProfile("Q4_K_M", 1.2, 1.8, 2.3, 3.5, 8, "Hafif 4-bit mantık"),
            "Q8_0": QuantProfile("Q8_0", 1.9, 2.6, 3.1, 4.5, 10, "8-bit yüksek doğruluk"),
        },
        default_quant="Q4_K_M",
    ),
    AIModel(
        id="gemma-2-2b",
        name="Gemma 2 2B",
        author="Google",
        category=ModelCategory.LIGHTWEIGHT,
        parameters_b=2.6,
        description="Google'ın geliştirdiği son derece optimize, akıcı ve güvenli kompakt dil modeli.",
        turkish_support=3,
        coding_score=5,
        reasoning_score=6,
        general_score=7,
        ollama_name="gemma2:2b",
        ollama_run_cmd="ollama run gemma2:2b",
        lm_studio_search="gemma-2-2b-it-gguf",
        huggingface_repo="bartowski/gemma-2-2b-it-GGUF",
        strengths=["Google kalitesi", "Hızlı yanıt", "Düşük bellek"],
        recommended_min_vram=2.5,
        recommended_min_ram=5.0,
        quant_profiles={
            "Q4_K_M": QuantProfile("Q4_K_M", 1.7, 2.4, 2.9, 4.0, 8, "4-bit"),
            "Q8_0": QuantProfile("Q8_0", 2.8, 3.6, 4.2, 5.5, 10, "8-bit"),
        },
        default_quant="Q4_K_M",
    ),

    # ---------------- 7B - 9B Standard / Sweet Spot (Best Overall) ----------------
    AIModel(
        id="llama-3.1-8b",
        name="Llama 3.1 8B",
        author="Meta",
        category=ModelCategory.GENERAL,
        parameters_b=8.0,
        description="Açık kaynak dünyasının altın standardı. 128k bağlam penceresi, mükemmel genel kültür, akıl yürütme ve çok dilli kabiliyet.",
        turkish_support=4,
        coding_score=8,
        reasoning_score=8,
        general_score=9,
        ollama_name="llama3.1:8b",
        ollama_run_cmd="ollama run llama3.1:8b",
        lm_studio_search="meta-llama-3.1-8b-instruct-gguf",
        huggingface_repo="bartowski/Meta-Llama-3.1-8B-Instruct-GGUF",
        strengths=["128k Context", "Evrensel bilgi birikimi", "Geniş ekosistem desteği"],
        recommended_min_vram=5.8,
        recommended_min_ram=12.0,
        quant_profiles={
            "Q4_K_M": QuantProfile("Q4_K_M", 4.9, 5.8, 6.7, 9.5, 8, "En popüler Q4 (6GB+ VRAM için ideal)"),
            "Q5_K_M": QuantProfile("Q5_K_M", 5.7, 6.6, 7.6, 11.0, 9, "8GB VRAM için altın denge"),
            "Q8_0": QuantProfile("Q8_0", 8.5, 9.6, 11.0, 15.0, 10, "12GB+ GPU için sıfır kayıp"),
        },
        default_quant="Q4_K_M",
    ),
    AIModel(
        id="qwen-2.5-7b",
        name="Qwen 2.5 7B",
        author="Alibaba",
        category=ModelCategory.GENERAL,
        parameters_b=7.6,
        description="7B segmentinin en güçlü çok dilli ve Türkçe anlama/yazma şampiyonu. Kodlama ve mantık testlerinde Llama 3.1 8B ile yarışır ve yer yer geçer.",
        turkish_support=5,
        coding_score=9,
        reasoning_score=8,
        general_score=9,
        ollama_name="qwen2.5:7b",
        ollama_run_cmd="ollama run qwen2.5:7b",
        lm_studio_search="qwen2.5-7b-instruct-gguf",
        huggingface_repo="Qwen/Qwen2.5-7B-Instruct-GGUF",
        strengths=["Türkçe desteğinde 1 numara", "Üst düzey kodlama", "128k Context"],
        recommended_min_vram=5.5,
        recommended_min_ram=12.0,
        quant_profiles={
            "Q4_K_M": QuantProfile("Q4_K_M", 4.7, 5.6, 6.5, 9.0, 8, "En iyi 4-bit denge"),
            "Q5_K_M": QuantProfile("Q5_K_M", 5.4, 6.3, 7.3, 10.5, 9, "Yüksek kaliteli 5-bit"),
            "Q8_0": QuantProfile("Q8_0", 8.1, 9.2, 10.5, 14.5, 10, "Kaybı sıfırlayan 8-bit"),
        },
        default_quant="Q4_K_M",
    ),
    AIModel(
        id="deepseek-r1-distill-qwen-7b",
        name="DeepSeek R1 Distill Qwen 7B",
        author="DeepSeek AI",
        category=ModelCategory.REASONING,
        parameters_b=7.6,
        description="DeepSeek-R1'in derin mantık ve düşünce zinciri (Thinking process) ile güçlendirilmiş versiyonu. Matematik, bulmaca ve algoritmada rakipsiz.",
        turkish_support=4,
        coding_score=9,
        reasoning_score=10,
        general_score=8,
        ollama_name="deepseek-r1:7b",
        ollama_run_cmd="ollama run deepseek-r1:7b",
        lm_studio_search="deepseek-r1-distill-qwen-7b-gguf",
        huggingface_repo="bartowski/DeepSeek-R1-Distill-Qwen-7B-GGUF",
        strengths=["Olağanüstü mantık & CoT", "Matematik ve Problem Çözme", "Kod Algoritmaları"],
        recommended_min_vram=5.5,
        recommended_min_ram=12.0,
        quant_profiles={
            "Q4_K_M": QuantProfile("Q4_K_M", 4.7, 5.6, 6.6, 9.0, 8, "Akıcı 4-bit mantık"),
            "Q5_K_M": QuantProfile("Q5_K_M", 5.4, 6.4, 7.4, 10.5, 9, "Derin akıl yürütme 5-bit"),
            "Q8_0": QuantProfile("Q8_0", 8.1, 9.3, 10.6, 14.5, 10, "Maksimum doğruluk 8-bit"),
        },
        default_quant="Q4_K_M",
    ),
    AIModel(
        id="deepseek-r1-distill-llama-8b",
        name="DeepSeek R1 Distill Llama 8B",
        author="DeepSeek AI",
        category=ModelCategory.REASONING,
        parameters_b=8.0,
        description="Llama 3.1 8B temeli üzerine DeepSeek-R1 düşünce zinciri damıtması. İngilizce mantık ve felsefi sorularda son derece başarılı.",
        turkish_support=4,
        coding_score=8,
        reasoning_score=9,
        general_score=8,
        ollama_name="deepseek-r1:8b",
        ollama_run_cmd="ollama run deepseek-r1:8b",
        lm_studio_search="deepseek-r1-distill-llama-8b-gguf",
        huggingface_repo="bartowski/DeepSeek-R1-Distill-Llama-8B-GGUF",
        strengths=["Llama mimarisi + R1 CoT", "Güçlü İngilizce muhakeme", "Hızlı çıkarım"],
        recommended_min_vram=5.8,
        recommended_min_ram=12.0,
        quant_profiles={
            "Q4_K_M": QuantProfile("Q4_K_M", 4.9, 5.8, 6.7, 9.5, 8, "4-bit"),
            "Q5_K_M": QuantProfile("Q5_K_M", 5.7, 6.6, 7.6, 11.0, 9, "5-bit"),
            "Q8_0": QuantProfile("Q8_0", 8.5, 9.6, 11.0, 15.0, 10, "8-bit"),
        },
        default_quant="Q4_K_M",
    ),
    AIModel(
        id="qwen-2.5-coder-7b",
        name="Qwen 2.5 Coder 7B",
        author="Alibaba",
        category=ModelCategory.CODING,
        parameters_b=7.6,
        description="Yerel çalışan en iyi 7B kodlama modeli. Python, JS, C++, Rust, Go, SQL vb. onlarca dilde GPT-4o-mini seviyesine yakın kod üretir.",
        turkish_support=4,
        coding_score=10,
        reasoning_score=8,
        general_score=8,
        ollama_name="qwen2.5-coder:7b",
        ollama_run_cmd="ollama run qwen2.5-coder:7b",
        lm_studio_search="qwen2.5-coder-7b-instruct-gguf",
        huggingface_repo="Qwen/Qwen2.5-Coder-7B-Instruct-GGUF",
        strengths=["Yazılımcılar için 1 numara", "Hata ayıklama & Refactoring", "Test yazımı"],
        recommended_min_vram=5.5,
        recommended_min_ram=12.0,
        quant_profiles={
            "Q4_K_M": QuantProfile("Q4_K_M", 4.7, 5.6, 6.5, 9.0, 8, "Hızlı kod asistanı"),
            "Q5_K_M": QuantProfile("Q5_K_M", 5.4, 6.3, 7.3, 10.5, 9, "Hatasız sözdizimi 5-bit"),
            "Q8_0": QuantProfile("Q8_0", 8.1, 9.2, 10.5, 14.5, 10, "Profesyonel 8-bit"),
        },
        default_quant="Q4_K_M",
    ),
    AIModel(
        id="gemma-2-9b",
        name="Gemma 2 9B",
        author="Google",
        category=ModelCategory.GENERAL,
        parameters_b=9.2,
        description="Google'ın amiral gemisi 9B modeli. Mimarisindeki yenilikler sayesinde 9B boyutunda olmasına rağmen 13-14B modellerin zekâsını yakalar.",
        turkish_support=4,
        coding_score=8,
        reasoning_score=8,
        general_score=9,
        ollama_name="gemma2:9b",
        ollama_run_cmd="ollama run gemma2:9b",
        lm_studio_search="gemma-2-9b-it-gguf",
        huggingface_repo="bartowski/gemma-2-9b-it-GGUF",
        strengths=["Google kalitesi", "Mükemmel metin yazımı", "Yüksek zekâ skoru"],
        recommended_min_vram=6.5,
        recommended_min_ram=14.0,
        quant_profiles={
            "Q4_K_M": QuantProfile("Q4_K_M", 5.6, 6.6, 7.8, 10.5, 8, "4-bit (8GB VRAM'de akıcı)"),
            "Q5_K_M": QuantProfile("Q5_K_M", 6.5, 7.6, 8.9, 12.0, 9, "5-bit"),
            "Q8_0": QuantProfile("Q8_0", 9.8, 11.2, 12.8, 17.0, 10, "8-bit"),
        },
        default_quant="Q4_K_M",
    ),

    # ---------------- 14B - 32B High-End / Deep Reasoning ----------------
    AIModel(
        id="qwen-2.5-14b",
        name="Qwen 2.5 14B",
        author="Alibaba",
        category=ModelCategory.GENERAL,
        parameters_b=14.7,
        description="12GB-16GB ekran kartları için mükemmel seviye. Bir önceki nesil 70B modellerin seviyesinde akıl yürütme, derin analiz ve Türkçe kabiliyeti.",
        turkish_support=5,
        coding_score=9,
        reasoning_score=9,
        general_score=10,
        ollama_name="qwen2.5:14b",
        ollama_run_cmd="ollama run qwen2.5:14b",
        lm_studio_search="qwen2.5-14b-instruct-gguf",
        huggingface_repo="Qwen/Qwen2.5-14B-Instruct-GGUF",
        strengths=["Üstün anlama kabiliyeti", "Geniş bilgi birikimi", "Türkçe & Çok dilli"],
        recommended_min_vram=10.0,
        recommended_min_ram=20.0,
        quant_profiles={
            "Q4_K_M": QuantProfile("Q4_K_M", 9.0, 10.2, 11.8, 16.0, 8, "12GB VRAM için harika"),
            "Q5_K_M": QuantProfile("Q5_K_M", 10.4, 11.8, 13.5, 18.5, 9, "16GB VRAM için ideal"),
            "Q8_0": QuantProfile("Q8_0", 15.6, 17.2, 19.5, 26.0, 10, "24GB VRAM için"),
        },
        default_quant="Q4_K_M",
    ),
    AIModel(
        id="deepseek-r1-distill-qwen-14b",
        name="DeepSeek R1 Distill Qwen 14B",
        author="DeepSeek AI",
        category=ModelCategory.REASONING,
        parameters_b=14.7,
        description="14B ölçeğinde olağanüstü akıl yürütme. Doktora seviyesinde karmaşık mantık ve teknik soruları adım adım düşünerek çözer.",
        turkish_support=4,
        coding_score=9,
        reasoning_score=10,
        general_score=9,
        ollama_name="deepseek-r1:14b",
        ollama_run_cmd="ollama run deepseek-r1:14b",
        lm_studio_search="deepseek-r1-distill-qwen-14b-gguf",
        huggingface_repo="bartowski/DeepSeek-R1-Distill-Qwen-14B-GGUF",
        strengths=["Derin düşünce zinciri", "Karmaşık problem çözme", "İleri düzey kod analizi"],
        recommended_min_vram=10.0,
        recommended_min_ram=20.0,
        quant_profiles={
            "Q4_K_M": QuantProfile("Q4_K_M", 9.0, 10.2, 11.8, 16.0, 8, "12GB VRAM için mükemmel"),
            "Q5_K_M": QuantProfile("Q5_K_M", 10.4, 11.8, 13.5, 18.5, 9, "16GB VRAM için ideal"),
            "Q8_0": QuantProfile("Q8_0", 15.6, 17.2, 19.5, 26.0, 10, "24GB VRAM"),
        },
        default_quant="Q4_K_M",
    ),
    AIModel(
        id="phi-4-14b",
        name="Phi-4 14B",
        author="Microsoft",
        category=ModelCategory.REASONING,
        parameters_b=14.0,
        description="Microsoft'un sentetik veriyle eğitilmiş en yeni mantık ve matematik devrim modeli. 14B boyutunda GPT-4 seviyesinde muhakeme sunar.",
        turkish_support=4,
        coding_score=9,
        reasoning_score=10,
        general_score=9,
        ollama_name="phi4",
        ollama_run_cmd="ollama run phi4",
        lm_studio_search="microsoft-phi-4-gguf",
        huggingface_repo="bartowski/phi-4-GGUF",
        strengths=["Microsoft'un en zeki modeli", "Matematik ve STEM lideri", "Yüksek doğruluk"],
        recommended_min_vram=9.5,
        recommended_min_ram=19.0,
        quant_profiles={
            "Q4_K_M": QuantProfile("Q4_K_M", 8.8, 9.9, 11.5, 15.5, 8, "Dengeli 4-bit"),
            "Q5_K_M": QuantProfile("Q5_K_M", 10.0, 11.4, 13.0, 17.5, 9, "Yüksek kaliteli 5-bit"),
            "Q8_0": QuantProfile("Q8_0", 15.0, 16.5, 18.8, 25.0, 10, "Tam 8-bit"),
        },
        default_quant="Q4_K_M",
    ),
    AIModel(
        id="qwen-2.5-coder-14b",
        name="Qwen 2.5 Coder 14B",
        author="Alibaba",
        category=ModelCategory.CODING,
        parameters_b=14.7,
        description="Yazılım geliştiriciler için devasa güç. Büyük kod tabanlarını anlama, fonksiyon yazma, karmaşık algoritma kurma konularında uzmandır.",
        turkish_support=4,
        coding_score=10,
        reasoning_score=9,
        general_score=8,
        ollama_name="qwen2.5-coder:14b",
        ollama_run_cmd="ollama run qwen2.5-coder:14b",
        lm_studio_search="qwen2.5-coder-14b-instruct-gguf",
        huggingface_repo="Qwen/Qwen2.5-Coder-14B-Instruct-GGUF",
        strengths=["İleri seviye kod üretimi", "Geniş proje analizi", "Tüm yazılım dilleri"],
        recommended_min_vram=10.0,
        recommended_min_ram=20.0,
        quant_profiles={
            "Q4_K_M": QuantProfile("Q4_K_M", 9.0, 10.2, 11.8, 16.0, 8, "12GB VRAM için harika"),
            "Q5_K_M": QuantProfile("Q5_K_M", 10.4, 11.8, 13.5, 18.5, 9, "16GB VRAM"),
            "Q8_0": QuantProfile("Q8_0", 15.6, 17.2, 19.5, 26.0, 10, "24GB VRAM"),
        },
        default_quant="Q4_K_M",
    ),
    AIModel(
        id="qwen-2.5-32b",
        name="Qwen 2.5 32B",
        author="Alibaba",
        category=ModelCategory.GENERAL,
        parameters_b=32.5,
        description="24GB VRAM'e sahip sistemlerde veya 32GB+ RAM üzerinde çalışan, eski 70B modellerin neredeyse tamamını geride bırakan süper zeka.",
        turkish_support=5,
        coding_score=10,
        reasoning_score=10,
        general_score=10,
        ollama_name="qwen2.5:32b",
        ollama_run_cmd="ollama run qwen2.5:32b",
        lm_studio_search="qwen2.5-32b-instruct-gguf",
        huggingface_repo="Qwen/Qwen2.5-32B-Instruct-GGUF",
        strengths=["Ödüllü zekâ performansı", "Olağanüstü Türkçe ve mantık", "Kurumsal seviye"],
        recommended_min_vram=19.0,
        recommended_min_ram=36.0,
        quant_profiles={
            "Q4_K_M": QuantProfile("Q4_K_M", 19.8, 21.5, 23.5, 32.0, 8, "24GB VRAM için harika"),
            "Q5_K_M": QuantProfile("Q5_K_M", 23.0, 25.0, 27.5, 38.0, 9, "Geniş VRAM/RAM gerektirir"),
        },
        default_quant="Q4_K_M",
    ),
    AIModel(
        id="deepseek-r1-distill-qwen-32b",
        name="DeepSeek R1 Distill Qwen 32B",
        author="DeepSeek AI",
        category=ModelCategory.REASONING,
        parameters_b=32.5,
        description="32B parametreli DeepSeek R1 mantık canavarı. OpenAI o1 seviyesine yaklaşan düşünce süreçleri ve analitik problem çözme gücü.",
        turkish_support=5,
        coding_score=10,
        reasoning_score=10,
        general_score=10,
        ollama_name="deepseek-r1:32b",
        ollama_run_cmd="ollama run deepseek-r1:32b",
        lm_studio_search="deepseek-r1-distill-qwen-32b-gguf",
        huggingface_repo="bartowski/DeepSeek-R1-Distill-Qwen-32B-GGUF",
        strengths=["o1 seviyesinde muhakeme", "Maksimum matematik & kod başarısı", "Kurumsal analiz"],
        recommended_min_vram=19.0,
        recommended_min_ram=36.0,
        quant_profiles={
            "Q4_K_M": QuantProfile("Q4_K_M", 19.8, 21.5, 23.5, 32.0, 8, "24GB VRAM için mükemmel"),
            "Q5_K_M": QuantProfile("Q5_K_M", 23.0, 25.0, 27.5, 38.0, 9, "En yüksek mantık 5-bit"),
        },
        default_quant="Q4_K_M",
    ),

    # ---------------- 70B Enterprise / Workstation ----------------
    AIModel(
        id="llama-3.3-70b",
        name="Llama 3.3 70B",
        author="Meta",
        category=ModelCategory.GENERAL,
        parameters_b=70.6,
        description="Meta'nın en güncel 70B amiral gemisi. GPT-4 seviyesinde genel zeka, olağanüstü yaratıcılık ve kapsamlı bilgi dağarcığı.",
        turkish_support=5,
        coding_score=10,
        reasoning_score=10,
        general_score=10,
        ollama_name="llama3.3:70b",
        ollama_run_cmd="ollama run llama3.3:70b",
        lm_studio_search="meta-llama-3.3-70b-instruct-gguf",
        huggingface_repo="bartowski/Llama-3.3-70B-Instruct-GGUF",
        strengths=["GPT-4 seviyesi", "Muhteşem yaratıcılık & analiz", "Endüstri standardı"],
        recommended_min_vram=40.0,
        recommended_min_ram=64.0,
        quant_profiles={
            "Q4_K_M": QuantProfile("Q4_K_M", 42.0, 45.0, 49.0, 64.0, 8, "4-bit (Çoklu GPU veya 64GB RAM)"),
            "Q5_K_M": QuantProfile("Q5_K_M", 48.0, 52.0, 56.0, 72.0, 9, "5-bit"),
        },
        default_quant="Q4_K_M",
    ),

    # ---------------- Vision & Multimodal ----------------
    AIModel(
        id="llama-3.2-vision-11b",
        name="Llama 3.2 Vision 11B",
        author="Meta",
        category=ModelCategory.VISION,
        parameters_b=10.6,
        description="Görsel ve resim yükleyip analiz yapabileceğiniz, grafik okuyabilen ve metin çıkarabilen Meta multimodal modeli.",
        turkish_support=4,
        coding_score=7,
        reasoning_score=8,
        general_score=9,
        ollama_name="llama3.2-vision:11b",
        ollama_run_cmd="ollama run llama3.2-vision:11b",
        lm_studio_search="llama-3.2-11b-vision-instruct-gguf",
        huggingface_repo="bartowski/Llama-3.2-11B-Vision-Instruct-GGUF",
        strengths=["Fotoğraf ve görsel anlama", "Belge/Grafik okuma", "Metin + Görsel sohbet"],
        recommended_min_vram=8.0,
        recommended_min_ram=16.0,
        quant_profiles={
            "Q4_K_M": QuantProfile("Q4_K_M", 7.8, 8.8, 10.0, 14.0, 8, "8GB+ VRAM için görsel model"),
            "Q8_0": QuantProfile("Q8_0", 12.0, 13.5, 15.2, 20.0, 10, "Yüksek çözünürlük 8-bit"),
        },
        default_quant="Q4_K_M",
    ),
    AIModel(
        id="minicpm-v-2.6",
        name="MiniCPM-V 2.6 (8B)",
        author="OpenBMB",
        category=ModelCategory.VISION,
        parameters_b=8.0,
        description="GPT-4V seviyesinde resim, video ve belge analizi yapabilen, düşük VRAM dostu üstün görme modeli.",
        turkish_support=3,
        coding_score=7,
        reasoning_score=8,
        general_score=8,
        ollama_name="minicpm-v",
        ollama_run_cmd="ollama run minicpm-v",
        lm_studio_search="minicpm-v-2_6-gguf",
        huggingface_repo="openbmb/MiniCPM-V-2_6-gguf",
        strengths=["Üstün OCR & Belge okuma", "Hafif VRAM tüketimi", "Görsel soru-cevap"],
        recommended_min_vram=6.0,
        recommended_min_ram=12.0,
        quant_profiles={
            "Q4_K_M": QuantProfile("Q4_K_M", 5.5, 6.5, 7.5, 10.0, 8, "6GB+ VRAM için ideal"),
            "Q8_0": QuantProfile("Q8_0", 8.8, 9.9, 11.2, 15.0, 10, "Yüksek netlik"),
        },
        default_quant="Q4_K_M",
    ),
]


def get_all_models() -> List[AIModel]:
    return MODEL_CATALOG


def get_model_by_id(model_id: str) -> Optional[AIModel]:
    for m in MODEL_CATALOG:
        if m.id == model_id:
            return m
    return None
