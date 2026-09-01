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

    BPW_MAP = {"Q4_K_M": 4.5, "Q5_K_M": 5.5, "Q8_0": 8.5, "FP16": 16.0}

    @classmethod
    def _estimate_speed(cls, params_b, quant_name, gpu_bw_gbps, ram_bw_gbps, 
                         vram_gb, is_moe, active_params_b, has_avx2, inference_mode):
        bpw = cls.BPW_MAP.get(quant_name, 4.5)
        
        # Model weight size in GB
        total_model_gb = (params_b * bpw) / (8 * 1.0)  # billions * bits / 8 = GB, + ~10% overhead
        total_model_gb *= 1.10  # 10% activation/tensor overhead
        
        # For MoE: active parameters determine decode throughput  
        active_b = active_params_b if (is_moe and active_params_b) else params_b
        active_model_gb = (active_b * bpw) / 8 * 1.10
        
        # KV cache rough estimate (assume 4k context for speed estimation)
        kv_cache_gb = 0.3 if params_b <= 3.5 else (0.5 if params_b <= 9 else (0.8 if params_b <= 16 else (1.2 if params_b <= 35 else 2.0)))
        
        GPU_EFF = 0.55   # GPU memory bandwidth utilization efficiency
        CPU_EFF_AVX2 = 0.45
        CPU_EFF_BASIC = 0.30
        cpu_eff = CPU_EFF_AVX2 if has_avx2 else CPU_EFF_BASIC
        
        if inference_mode == InferenceMode.FULL_VRAM:
            # Full GPU: speed = (GPU_BW * efficiency) / (active_model_size + kv_cache)
            tps = (gpu_bw_gbps * GPU_EFF) / (active_model_gb + kv_cache_gb) if (active_model_gb + kv_cache_gb) > 0 else 999
            return tps
            
        elif inference_mode == InferenceMode.PARTIAL_OFFLOAD:
            # Hybrid: Amdahl's Law - GPU handles fraction, CPU handles rest
            gpu_fraction = min(1.0, vram_gb / (total_model_gb + kv_cache_gb)) if (total_model_gb + kv_cache_gb) > 0 else 1.0
            t_gpu = (gpu_fraction * active_model_gb) / (gpu_bw_gbps * GPU_EFF) if gpu_bw_gbps > 0 else 999
            t_cpu = ((1 - gpu_fraction) * active_model_gb) / (ram_bw_gbps * cpu_eff) if ram_bw_gbps > 0 else 999
            pcie_overhead = 0.002  # ~2ms PCIe transfer latency per token
            t_total = t_gpu + t_cpu + pcie_overhead
            tps = 1.0 / t_total if t_total > 0 else 0.5
            return tps
            
        else:  # CPU_ONLY
            # Pure CPU: speed = (RAM_BW * cpu_efficiency) / (active_model_size + kv_cache)
            tps = (ram_bw_gbps * cpu_eff) / (active_model_gb + kv_cache_gb) if (active_model_gb + kv_cache_gb) > 0 else 999
            return tps

    @classmethod
    def evaluate_model(cls, specs: SystemSpecs, model: AIModel) -> ModelRecommendation:
        from datetime import datetime
        gpu: Optional[GPUInfo] = specs.primary_gpu
        vram = specs.total_dedicated_vram_gb
        gpu_bw_gbps = (gpu.memory_bandwidth_gbps * max(1, specs.gpu_count)) if gpu else 0.0
        ram_bw_gbps = specs.ram_bandwidth_gbps
        is_nvidia = bool(gpu and gpu.vendor == "NVIDIA")
        total_ram = specs.ram_total_gb
        avail_ram = specs.ram_available_gb
        has_avx2 = specs.cpu.has_avx2
        is_moe = model.is_moe
        active_params_b = model.active_params_b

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
        
        if is_moe:
            notes.append(f"MoE Architecture: {model.parameters_b}B total / {active_params_b}B active per token")

        # Inference Mode & Score Calculation
        if vram > 0 and vram_needed <= (vram * 0.92):
            mode = InferenceMode.FULL_VRAM
            badge_label = "⚡ 100% GPU VRAM"
            if is_moe: badge_label += " (MoE)"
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
                
            if is_moe:
                base_score += 3

            fit_score = min(100, base_score)
            notes.append("100% of model layers loaded into GPU VRAM for maximum speed.")

        elif vram > 0 and (vram_needed * 0.45) <= vram and ram_needed <= (total_ram * 0.88):
            mode = InferenceMode.PARTIAL_OFFLOAD
            badge_label = "⚖️ Hybrid (GPU + RAM)"
            if is_moe: badge_label += " (MoE)"
            status_label = "Hybrid Mode (Partial GPU Offload)"
            status_color = "#3B82F6"  # Royal Blue

            fit_score = 74
            context_comfort = "4k - 8k Context (Hybrid)"
            notes.append(f"Model split between {vram:.1f} GB VRAM and System RAM.")

        elif ram_needed <= (avail_ram * 0.85) or ram_needed <= (total_ram * 0.80):
            mode = InferenceMode.CPU_ONLY
            badge_label = "💻 Pure CPU / AVX2"
            if is_moe: badge_label += " (MoE)"
            status_label = "CPU Mode (Optimized)"
            status_color = "#F59E0B"  # Amber

            fit_score = 62 if has_avx2 else 45
            context_comfort = "2k - 4k Context (CPU Bound)"
            notes.append("Running on CPU instructions. Performance depends on RAM speed.")

        else:
            mode = InferenceMode.CPU_ONLY
            badge_label = "⚠️ Insufficient RAM"
            if is_moe: badge_label += " (MoE)"
            status_label = "Out of Memory"
            status_color = "#EF4444"  # Red
            fit_score = 25
            context_comfort = "Low Memory Warning"
            notes.append("System memory is insufficient for this model.")

        current_year = datetime.now().year
        if model.release_year and model.release_year >= current_year:
            fit_score = min(100, fit_score + 2)

        tps = cls._estimate_speed(
            model.parameters_b, quant.quant_name, gpu_bw_gbps, ram_bw_gbps, vram, 
            is_moe, active_params_b, has_avx2, mode
        )
        
        tps = max(0.5, round(tps, 1))
        if mode == InferenceMode.CPU_ONLY and fit_score == 25: # OOM
            speed_str = "< 1 tok/s"
        else:
            if tps >= 10:
                speed_str = f"~{int(tps)} tok/s"
            else:
                speed_str = f"~{tps:.1f} tok/s"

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

        vram = specs.total_dedicated_vram_gb
        
        # Determine parameter range targets based on hardware tier
        if vram >= 24:
            speed_max_b = 14.0    # Speed champion = fast big model
            sweet_min_b = 14.0    # Sweet spot = 14B-35B
            sweet_max_b = 35.0
        elif vram >= 12:
            speed_max_b = 9.0
            sweet_min_b = 7.0
            sweet_max_b = 16.0
        elif vram >= 7.5:
            speed_max_b = 3.5
            sweet_min_b = 7.0
            sweet_max_b = 9.5
        elif vram >= 4:
            speed_max_b = 3.5
            sweet_min_b = 3.0
            sweet_max_b = 8.0
        else:
            speed_max_b = 1.5
            sweet_min_b = 1.0
            sweet_max_b = 3.5
        
        # Speed Champion: best fitting model up to speed_max_b
        for r in evaluated:
            if r.model.parameters_b <= speed_max_b and r.fit_score >= 80:
                speed_champ = r
                speed_champ.is_top_pick = True
                speed_champ.rank_category = "⚡ Speed Champion"
                break
        
        # Sweet Spot: largest GENERAL model in sweet range with good fit
        for r in evaluated:
            if sweet_min_b <= r.model.parameters_b <= sweet_max_b and r.fit_score >= 75:
                if r.model.category == ModelCategory.GENERAL or not sweet_spot:
                    sweet_spot = r
                    sweet_spot.is_top_pick = True
                    sweet_spot.rank_category = "⚖️ Sweet Spot"
                    break
        
        # Deep Reasoning: largest REASONING model with fit >= 70
        for r in evaluated:
            if r.model.category == ModelCategory.REASONING and r.fit_score >= 65:
                max_intel = r
                max_intel.is_top_pick = True
                max_intel.rank_category = "🧠 Deep Reasoning"
                break
        
        # Coding: largest CODING model with fit >= 70  
        for r in evaluated:
            if r.model.category == ModelCategory.CODING and r.fit_score >= 65:
                best_coder = r
                best_coder.is_top_pick = True
                best_coder.rank_category = "💻 Coding & Dev"
                break
        
        # Vision: largest VISION model with fit >= 60
        for r in evaluated:
            if r.model.category == ModelCategory.VISION and r.fit_score >= 60:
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
