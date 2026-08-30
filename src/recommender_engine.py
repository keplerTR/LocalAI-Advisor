"""
Recommender Engine Module for LocalAI Advisor
Analyzes system hardware against model database to compute fit scores, memory footprints, inference modes, and speed estimates.
"""

from dataclasses import dataclass
from typing import List, Dict, Any, Optional
from hardware_scanner import SystemSpecs, GPUInfo
from model_database import (
    AIModel,
    ModelCategory,
    InferenceMode,
    QuantProfile,
    get_all_models,
)


@dataclass
class ModelRecommendation:
    model: AIModel
    selected_quant: QuantProfile
    inference_mode: InferenceMode
    fit_score: int                 # 0 to 100
    estimated_speed_tps: str       # e.g. "45 - 60 tok/sn"
    speed_numeric: float           # for sorting
    vram_needed_gb: float
    ram_needed_gb: float
    status_label: str              # "Kusursuz Uyum", "Çok İyi", "Dengeli", "Sınırda", "Yetersiz Bellek"
    status_color: str              # Hex color for UI: "#10B981" (green), "#F59E0B" (amber), etc.
    badge_label: str               # e.g. "%100 GPU", "Hibrit", "CPU"
    context_comfort: str           # "4k-8k Rahat", "32k+", "Sadece 2k-4k"
    notes: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "model": self.model.to_dict(),
            "selected_quant": self.selected_quant.quant_name,
            "inference_mode": self.inference_mode.value,
            "fit_score": self.fit_score,
            "estimated_speed_tps": self.estimated_speed_tps,
            "vram_needed_gb": self.vram_needed_gb,
            "ram_needed_gb": self.ram_needed_gb,
            "status_label": self.status_label,
            "badge_label": self.badge_label,
            "context_comfort": self.context_comfort,
            "notes": self.notes,
        }


@dataclass
class SystemRecommendationReport:
    specs: SystemSpecs
    speed_champion: Optional[ModelRecommendation] = None
    sweet_spot: Optional[ModelRecommendation] = None
    max_intelligence: Optional[ModelRecommendation] = None
    best_coder: Optional[ModelRecommendation] = None
    best_vision: Optional[ModelRecommendation] = None
    all_recommendations: List[ModelRecommendation] = None

    def __post_init__(self):
        if self.all_recommendations is None:
            self.all_recommendations = []


class RecommenderEngine:
    """Evaluates and scores models based on hardware specs."""

    @classmethod
    def evaluate_system(cls, specs: SystemSpecs, models: Optional[List[AIModel]] = None) -> SystemRecommendationReport:
        if models is None:
            try:
                from online_model_sync import OnlineModelSync
                models = OnlineModelSync.load_cached_models()
            except ImportError:
                models = get_all_models()

        evaluations: List[ModelRecommendation] = []

        for model in models:
            rec = cls._evaluate_model(specs, model)
            if rec:
                evaluations.append(rec)

        # Sort all recommendations by fit score descending
        evaluations.sort(key=lambda r: (r.fit_score, r.speed_numeric), reverse=True)

        report = SystemRecommendationReport(specs=specs, all_recommendations=evaluations)
        cls._pick_featured_recommendations(report)
        return report

    @classmethod
    def _evaluate_model(cls, specs: SystemSpecs, model: AIModel) -> Optional[ModelRecommendation]:
        gpu = specs.primary_gpu
        vram_total = gpu.vram_total_gb if (gpu and gpu.is_dedicated) else 0.0
        vram_free = gpu.vram_free_gb if (gpu and gpu.is_dedicated and gpu.vram_free_gb > 0) else vram_total
        ram_total = specs.ram_total_gb
        ram_avail = specs.ram_available_gb
        is_nvidia = bool(gpu and gpu.vendor == "NVIDIA")
        has_avx2 = specs.cpu.has_avx2

        # 1. Select optimal quantization based on hardware capacity
        selected_quant = model.get_quant(model.default_quant)

        # Check if high-tier quant (Q8_0 / Q5_K_M) fits comfortably in VRAM
        if "Q8_0" in model.quant_profiles and vram_total >= model.quant_profiles["Q8_0"].min_vram_gb_8k + 2.0:
            selected_quant = model.quant_profiles["Q8_0"]
        elif "Q5_K_M" in model.quant_profiles and vram_total >= model.quant_profiles["Q5_K_M"].min_vram_gb_8k + 1.0:
            selected_quant = model.quant_profiles["Q5_K_M"]
        elif "Q4_K_M" in model.quant_profiles:
            selected_quant = model.quant_profiles["Q4_K_M"]

        vram_needed_4k = selected_quant.min_vram_gb_4k
        vram_needed_8k = selected_quant.min_vram_gb_8k
        ram_needed_cpu = selected_quant.min_ram_gb_cpu

        # 2. Determine Inference Mode & Viability
        inference_mode: InferenceMode
        speed_numeric: float = 0.0
        speed_tps_str: str = ""
        badge_label: str = ""
        status_label: str = ""
        status_color: str = ""
        context_comfort: str = ""
        fit_score: int = 50
        notes: str = ""

        # Case A: Fits completely in VRAM (Fastest)
        if vram_total >= vram_needed_4k and vram_total > 0:
            inference_mode = InferenceMode.FULL_VRAM
            badge_label = "⚡ %100 GPU VRAM"

            # Speed calculation based on GPU class
            if is_nvidia and vram_total >= 16.0:
                base_speed = 70.0 / (model.parameters_b ** 0.45)
            elif is_nvidia and vram_total >= 8.0:
                base_speed = 55.0 / (model.parameters_b ** 0.45)
            elif gpu.vendor == "AMD" or gpu.vendor == "Intel":
                base_speed = 40.0 / (model.parameters_b ** 0.45)
            else:
                base_speed = 28.0 / (model.parameters_b ** 0.45)

            if model.parameters_b <= 3.5:
                speed_numeric = base_speed * 1.5
                speed_tps_str = f"~{int(speed_numeric*0.85)}-{int(speed_numeric*1.15)} tok/sn"
            elif model.parameters_b <= 9.5:
                speed_numeric = base_speed
                speed_tps_str = f"~{int(speed_numeric*0.85)}-{int(speed_numeric*1.15)} tok/sn"
            else:
                speed_numeric = base_speed * 0.8
                speed_tps_str = f"~{int(speed_numeric*0.85)}-{int(speed_numeric*1.15)} tok/sn"

            # Context capacity
            if vram_total >= vram_needed_8k + 2.0:
                context_comfort = "32k+ Uzun Bağlam"
                fit_score = 95
                status_label = "Mükemmel Uyum"
                status_color = "#10B981"  # Emerald Green
                notes = "Ekran kartınız bu modeli tamamen VRAM içine alıp en yüksek hızda çalıştırır."
            elif vram_total >= vram_needed_4k:
                context_comfort = "4k - 8k Standart"
                fit_score = 90
                status_label = "Tam GPU Desteği"
                status_color = "#10B981"
                notes = "Model VRAM'e sığar, akıcı ve anlık yanıt verir."

        # Case B: Hybrid Partial GPU + RAM Offload
        elif (vram_total + (ram_avail * 0.75)) >= ram_needed_cpu and vram_total >= 2.0:
            inference_mode = InferenceMode.PARTIAL_OFFLOAD
            badge_label = "⚖️ Hibrit (GPU + RAM)"

            # Speed is limited by PCIe/RAM bandwidth
            if is_nvidia:
                speed_numeric = 18.0 / (model.parameters_b ** 0.4)
            else:
                speed_numeric = 13.0 / (model.parameters_b ** 0.4)

            speed_numeric = max(5.0, speed_numeric)
            speed_tps_str = f"~{int(speed_numeric*0.8)}-{int(speed_numeric*1.2)} tok/sn"
            context_comfort = "4k - 8k (Hibrit)"
            fit_score = 75
            status_label = "Hibrit Çalışır"
            status_color = "#3B82F6"  # Blue
            notes = f"Model katmanları VRAM ({vram_total:.1f}GB) ile sistem RAM'i arasında paylaştırılır."

        # Case C: Pure CPU + RAM
        elif (ram_avail >= ram_needed_cpu * 0.9) or (ram_total >= ram_needed_cpu + 3.0):
            inference_mode = InferenceMode.CPU_ONLY
            badge_label = "💻 Saf CPU / AVX2"

            cpu_multiplier = 1.3 if has_avx2 else 0.8
            cpu_cores = specs.cpu.physical_cores
            speed_numeric = (8.0 * cpu_multiplier * (cpu_cores / 6.0)) / (model.parameters_b ** 0.5)
            speed_numeric = max(2.5, min(20.0, speed_numeric))
            speed_tps_str = f"~{int(speed_numeric*0.8)}-{int(speed_numeric*1.2)} tok/sn"

            if model.parameters_b <= 4.0:
                context_comfort = "4k - 8k"
                fit_score = 70
                status_label = "CPU Uyumlu (Akıcı)"
                status_color = "#F59E0B"  # Amber
                notes = "Model küçük olduğu için CPU ve RAM üzerinde rahatlıkla çalışır."
            elif model.parameters_b <= 9.0:
                context_comfort = "2k - 4k"
                fit_score = 55
                status_label = "CPU'da Yavaş Çalışır"
                status_color = "#F59E0B"
                notes = "CPU üzerinde çalışabilir ancak cevap üretimi GPU'ya göre daha yavaştır."
            else:
                context_comfort = "Sadece 2k"
                fit_score = 40
                status_label = "Ağır Model (Düşük Hız)"
                status_color = "#EF4444"  # Red
                notes = "Büyük model CPU üzerinde çok yavaş çalışabilir, daha hafif modeller önerilir."

        # Case D: Out of Memory (Not enough RAM/VRAM)
        else:
            inference_mode = InferenceMode.CPU_ONLY
            badge_label = "⚠️ Yetersiz Bellek"
            speed_numeric = 1.0
            speed_tps_str = "< 2 tok/sn"
            context_comfort = "Yetersiz RAM"
            fit_score = 15
            status_label = "Donanım Yetersiz"
            status_color = "#EF4444"
            notes = f"Bu modeli çalıştırmak için en az {ram_needed_cpu:.1f} GB RAM veya {vram_needed_4k:.1f} GB VRAM gerekir."

        # Adjust score for Turkish support, reasoning, coding bonuses
        if model.turkish_support == 5:
            fit_score = min(100, fit_score + 2)

        return ModelRecommendation(
            model=model,
            selected_quant=selected_quant,
            inference_mode=inference_mode,
            fit_score=fit_score,
            estimated_speed_tps=speed_tps_str,
            speed_numeric=round(speed_numeric, 1),
            vram_needed_gb=vram_needed_4k,
            ram_needed_gb=ram_needed_cpu,
            status_label=status_label,
            status_color=status_color,
            badge_label=badge_label,
            context_comfort=context_comfort,
            notes=notes,
        )

    @classmethod
    def _pick_featured_recommendations(cls, report: SystemRecommendationReport):
        """Picks the 5 featured recommendation cards."""
        candidates = [r for r in report.all_recommendations if r.fit_score >= 50]
        if not candidates:
            candidates = report.all_recommendations

        # 1. Speed Champion: highest speed_numeric with good general score
        fast_candidates = sorted(
            [c for c in candidates if c.model.parameters_b <= 4.0 or c.inference_mode == InferenceMode.FULL_VRAM],
            key=lambda r: (r.speed_numeric, r.fit_score),
            reverse=True,
        )
        if fast_candidates:
            report.speed_champion = fast_candidates[0]

        # 2. Sweet Spot / Recommended: optimal balance of intelligence (7B-9B preferably) & high fit score
        sweet_candidates = sorted(
            [c for c in candidates if c.fit_score >= 70],
            key=lambda r: (r.fit_score, r.model.general_score, r.speed_numeric),
            reverse=True,
        )
        if sweet_candidates:
            # Pick a 7B-9B model if available with good fit, else the highest score
            mid_sized = [c for c in sweet_candidates if 6.0 <= c.model.parameters_b <= 10.0]
            report.sweet_spot = mid_sized[0] if mid_sized else sweet_candidates[0]

        # 3. Maximum Intelligence / Reasoning: Highest reasoning score that still runs
        reasoning_candidates = sorted(
            [c for c in candidates if c.fit_score >= 50],
            key=lambda r: (r.model.reasoning_score, r.model.parameters_b, r.fit_score),
            reverse=True,
        )
        if reasoning_candidates:
            report.max_intelligence = reasoning_candidates[0]

        # 4. Best Coder: Highest coding score
        coder_candidates = sorted(
            [c for c in candidates if c.model.category == ModelCategory.CODING and c.fit_score >= 50],
            key=lambda r: (r.model.coding_score, r.fit_score, r.speed_numeric),
            reverse=True,
        )
        if coder_candidates:
            report.best_coder = coder_candidates[0]

        # 5. Best Vision:
        vision_candidates = sorted(
            [c for c in candidates if c.model.category == ModelCategory.VISION and c.fit_score >= 40],
            key=lambda r: (r.fit_score, r.speed_numeric),
            reverse=True,
        )
        if vision_candidates:
            report.best_vision = vision_candidates[0]


if __name__ == "__main__":
    import sys
    # Fix Turkish UTF-8 console output for testing
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    from hardware_scanner import HardwareScanner

    specs = HardwareScanner.scan_system()
    report = RecommenderEngine.evaluate_system(specs)

    print("=== SİSTEM MODEL TAVSİYE RAPORU ===")
    print(f"Cihaz: {specs.cpu.name} | GPU: {specs.primary_gpu.name if specs.primary_gpu else 'Yok'} ({specs.primary_gpu.vram_total_gb if specs.primary_gpu else 0} GB VRAM)")
    print(f"Tier: {specs.hardware_tier_tr}\n")

    if report.speed_champion:
        print(f"⚡ IŞIK HIZI: {report.speed_champion.model.name} ({report.speed_champion.badge_label}) -> {report.speed_champion.estimated_speed_tps}")
    if report.sweet_spot:
        print(f"⚖️ EN İYİ DENGE: {report.sweet_spot.model.name} ({report.sweet_spot.badge_label}) -> {report.sweet_spot.estimated_speed_tps}")
    if report.max_intelligence:
        print(f"🧠 DERİN MANTIK: {report.max_intelligence.model.name} ({report.max_intelligence.badge_label}) -> {report.max_intelligence.estimated_speed_tps}")
    if report.best_coder:
        print(f"💻 EN İYİ KODLAMA: {report.best_coder.model.name} ({report.best_coder.badge_label}) -> {report.best_coder.estimated_speed_tps}")
