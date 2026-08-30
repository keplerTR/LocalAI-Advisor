"""
Recommender Engine Module for LocalAI Advisor
Calculates hardware-to-model fit scores, evaluates VRAM/RAM constraints,
predicts inference token/s speeds, and produces categorized recommendations.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any

from hardware_scanner import SystemSpecs, GPUInfo, CPUInfo
from model_database import (
    AIModel,
    QuantProfile,
    ModelCategory,
    InferenceMode,
    MODEL_CATALOG,
)


@dataclass
class ModelRecommendation:
    model: AIModel
    selected_quant: QuantProfile
    inference_mode: InferenceMode
    fit_score: int              # 0 - 100
    status_label: str           # e.g. "Optimal (100% GPU VRAM)", "Hybrid Offload"
    status_color: str           # HEX color code
    badge_label: str            # e.g. "⚡ 100% GPU VRAM"
    estimated_speed_tps: str    # e.g. "65 - 85 tok/s"
    vram_needed_gb: float
    ram_needed_gb: float
    context_comfort: str        # e.g. "32k+ Long Context", "4k - 8k Standard"
    is_top_pick: bool = False
    rank_category: str = ""     # "⚡ Speed Champion", "⚖️ Sweet Spot", etc.
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "model": self.model.to_dict(),
            "selected_quant": {
                "name": self.selected_quant.quant_name,
                "file_size_gb": self.selected_quant.file_size_gb,
            },
            "inference_mode": self.inference_mode.value,
            "fit_score": self.fit_score,
            "status_label": self.status_label,
            "status_color": self.status_color,
            "badge_label": self.badge_label,
            "estimated_speed_tps": self.estimated_speed_tps,
            "vram_needed_gb": self.vram_needed_gb,
            "ram_needed_gb": self.ram_needed_gb,
            "context_comfort": self.context_comfort,
            "is_top_pick": self.is_top_pick,
            "rank_category": self.rank_category,
            "notes": self.notes,
        }


@dataclass
class SystemRecommendationReport:
    specs: SystemSpecs
    all_recommendations: List[ModelRecommendation]
    speed_champion: Optional[ModelRecommendation] = None
    sweet_spot: Optional[ModelRecommendation] = None
    max_intelligence: Optional[ModelRecommendation] = None
    best_coder: Optional[ModelRecommendation] = None
    best_vision: Optional[ModelRecommendation] = None

    def get_by_category(self, category: ModelCategory) -> List[ModelRecommendation]:
        return [r for r in self.all_recommendations if r.model.category == category]


class RecommenderEngine:
    """Calculates hardware-model compatibility, speed, and ranking."""

    @classmethod
    def evaluate_model(cls, specs: SystemSpecs, model: AIModel) -> ModelRecommendation:
        gpu: Optional[GPUInfo] = specs.primary_gpu
        vram = gpu.vram_total_gb if (gpu and gpu.is_dedicated) else 0.0
        is_nvidia = bool(gpu and gpu.vendor == "NVIDIA")
        total_ram = specs.ram_total_gb
        avail_ram = specs.ram_available_gb
        has_avx2 = specs.cpu.has_avx2

        # Select best quantization profile based on hardware
        preferred_quant_names = ["Q5_K_M", "Q4_K_M", "Q8_0"] if vram >= 12.0 else ["Q4_K_M", "Q5_K_M", "Q8_0"]
        quant: QuantProfile = model.get_quant(model.default_quant)
        for q_name in preferred_quant_names:
            if q_name in model.quant_profiles:
                candidate = model.quant_profiles[q_name]
                if vram > 0 and candidate.min_vram_gb_4k <= (vram * 0.95):
                    quant = candidate
                    break
                elif vram == 0 and candidate.min_ram_gb_cpu <= (avail_ram * 0.85):
                    quant = candidate
                    break

        vram_needed = quant.min_vram_gb_4k
        ram_needed = quant.min_ram_gb_cpu
        notes = []

        # Inference Mode & Score Calculation
        if vram > 0 and vram_needed <= (vram * 0.92):
            mode = InferenceMode.FULL_VRAM
            badge_label = "⚡ 100% GPU VRAM"
            status_label = "Perfect Fit (Full VRAM)"
            status_color = "#10B981"  # Emerald Green

            base_score = 92
            remaining_vram = vram - vram_needed
            if remaining_vram >= 4.0:
                context_comfort = "32k+ Long Context (Plenty of VRAM)"
                base_score += 8
            elif remaining_vram >= 1.5:
                context_comfort = "8k - 16k Standard Context"
                base_score += 5
            else:
                context_comfort = "4k - 8k Context Window"
                base_score += 2

            fit_score = min(100, base_score)

            # Speed estimation
            if model.parameters_b <= 3.5:
                speed_str = "80 - 130+ tok/s" if is_nvidia else "60 - 95 tok/s"
            elif model.parameters_b <= 9.0:
                speed_str = "45 - 75 tok/s" if is_nvidia else "35 - 55 tok/s"
            elif model.parameters_b <= 16.0:
                speed_str = "25 - 45 tok/s" if is_nvidia else "18 - 30 tok/s"
            elif model.parameters_b <= 35.0:
                speed_str = "15 - 28 tok/s" if is_nvidia else "10 - 20 tok/s"
            else:
                speed_str = "8 - 16 tok/s"

            notes.append("100% of model layers loaded into GPU VRAM for maximum speed.")

        elif vram > 0 and (vram_needed * 0.45) <= vram and ram_needed <= (total_ram * 0.88):
            mode = InferenceMode.PARTIAL_OFFLOAD
            badge_label = "⚖️ Hybrid (GPU + RAM)"
            status_label = "Hybrid Mode (Partial GPU Offload)"
            status_color = "#3B82F6"  # Royal Blue

            fit_score = 74
            context_comfort = "4k - 8k Context (Hybrid)"
            notes.append(f"Model split between {vram:.1f} GB VRAM and System RAM.")

            if model.parameters_b <= 9.0:
                speed_str = "15 - 28 tok/s"
            elif model.parameters_b <= 16.0:
                speed_str = "8 - 16 tok/s"
            else:
                speed_str = "4 - 8 tok/s"

        elif ram_needed <= (avail_ram * 0.85) or ram_needed <= (total_ram * 0.80):
            mode = InferenceMode.CPU_ONLY
            badge_label = "💻 Pure CPU / AVX2"
            status_label = "CPU Mode (Optimized)"
            status_color = "#F59E0B"  # Amber

            fit_score = 62 if has_avx2 else 45
            context_comfort = "2k - 4k Context (CPU Bound)"
            notes.append("Running on CPU instructions. Performance depends on RAM speed.")

            if model.parameters_b <= 3.5:
                speed_str = "18 - 35 tok/s" if has_avx2 else "10 - 18 tok/s"
            elif model.parameters_b <= 9.0:
                speed_str = "6 - 14 tok/s" if has_avx2 else "3 - 7 tok/s"
            elif model.parameters_b <= 16.0:
                speed_str = "3 - 7 tok/s"
            else:
                speed_str = "1 - 3 tok/s (Slow)"

        else:
            mode = InferenceMode.CPU_ONLY
            badge_label = "⚠️ Insufficient RAM"
            status_label = "Out of Memory"
            status_color = "#EF4444"  # Red
            fit_score = 25
            context_comfort = "Low Memory Warning"
            speed_str = "< 1 tok/s"
            notes.append("System memory is insufficient for this model.")

        return ModelRecommendation(
            model=model,
            selected_quant=quant,
            inference_mode=mode,
            fit_score=fit_score,
            status_label=status_label,
            status_color=status_color,
            badge_label=badge_label,
            estimated_speed_tps=speed_str,
            vram_needed_gb=vram_needed,
            ram_needed_gb=ram_needed,
            context_comfort=context_comfort,
            notes=notes,
        )

    @classmethod
    def evaluate_system(
        cls, specs: SystemSpecs, models: Optional[List[AIModel]] = None
    ) -> SystemRecommendationReport:
        model_list = models if models is not None else MODEL_CATALOG
        evaluated: List[ModelRecommendation] = []

        for m in model_list:
            rec = cls.evaluate_model(specs, m)
            evaluated.append(rec)

        evaluated.sort(key=lambda r: (r.fit_score, r.model.parameters_b), reverse=True)

        speed_champ = None
        sweet_spot = None
        max_intel = None
        best_coder = None
        best_vision = None

        # 1. ⚡ Speed Champion
        for r in evaluated:
            if r.model.parameters_b <= 3.5 and r.fit_score >= 80:
                speed_champ = r
                speed_champ.is_top_pick = True
                speed_champ.rank_category = "⚡ Speed Champion"
                break

        # 2. ⚖️ Sweet Spot
        for r in evaluated:
            if 7.0 <= r.model.parameters_b <= 9.5 and r.fit_score >= 85 and r.model.category == ModelCategory.GENERAL:
                sweet_spot = r
                sweet_spot.is_top_pick = True
                sweet_spot.rank_category = "⚖️ Sweet Spot"
                break
        if not sweet_spot:
            for r in evaluated:
                if 3.0 <= r.model.parameters_b <= 9.5 and r.fit_score >= 70:
                    sweet_spot = r
                    sweet_spot.is_top_pick = True
                    sweet_spot.rank_category = "⚖️ Sweet Spot"
                    break

        # 3. 🧠 Deep Reasoning
        for r in evaluated:
            if r.model.category == ModelCategory.REASONING and r.fit_score >= 70:
                max_intel = r
                max_intel.is_top_pick = True
                max_intel.rank_category = "🧠 Deep Reasoning"
                break

        # 4. 💻 Coding & Dev
        for r in evaluated:
            if r.model.category == ModelCategory.CODING and r.fit_score >= 70:
                best_coder = r
                best_coder.is_top_pick = True
                best_coder.rank_category = "💻 Coding & Dev"
                break

        # 5. 👁️ Vision
        for r in evaluated:
            if r.model.category == ModelCategory.VISION and r.fit_score >= 65:
                best_vision = r
                best_vision.is_top_pick = True
                best_vision.rank_category = "👁️ Vision & Multimodal"
                break

        return SystemRecommendationReport(
            specs=specs,
            all_recommendations=evaluated,
            speed_champion=speed_champ,
            sweet_spot=sweet_spot,
            max_intelligence=max_intel,
            best_coder=best_coder,
            best_vision=best_vision,
        )
