"""
Hardware Scanner Module for LocalAI Advisor
High-speed, native Windows in-process hardware diagnostic engine.
Scans CPU, AVX/AVX2/AVX-512 instructions, dedicated GPUs (NVIDIA/AMD/Intel VRAM),
System RAM, and physical storage media (NVMe SSD, SATA SSD, HDD).
"""

import os
import sys
import platform
import subprocess
import json
import ctypes
from dataclasses import dataclass, field, asdict
from typing import List, Optional, Dict, Any

try:
    import psutil
except ImportError:
    psutil = None

# Attempt NVIDIA NVML import
HAS_NVML = False
try:
    import pynvml
    pynvml.nvmlInit()
    HAS_NVML = True
except Exception:
    HAS_NVML = False


@dataclass
class DiskInfo:
    mountpoint: str        # e.g. "C:\\"
    device: str            # e.g. "C:\\"
    fstype: str            # "NTFS", "FAT32", etc.
    total_gb: float
    free_gb: float
    used_percent: float
    is_system_drive: bool
    drive_type: str = "Disk"               # "NVMe SSD", "SATA SSD", "SSD", "HDD", "Disk"
    drive_model: str = "Unknown Drive"
    speed_rating: str = "Standard (HDD)"   # "Ultra Fast (NVMe)", "Fast (SATA SSD)", "Standard (HDD)"
    is_best_for_models: bool = False
    recommendation_reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class GPUInfo:
    name: str
    vendor: str  # "NVIDIA", "AMD", "Intel", "Other"
    vram_total_gb: float
    vram_free_gb: float = 0.0
    driver_version: str = "Unknown"
    cuda_available: bool = False
    cuda_compute_capability: str = ""
    is_dedicated: bool = True
    memory_bandwidth_gbps: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class CPUInfo:
    name: str
    architecture: str
    physical_cores: int
    logical_cores: int
    base_ghz: float = 0.0
    has_avx: bool = False
    has_avx2: bool = False
    has_avx512: bool = False
    has_neon: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class SystemSpecs:
    os_name: str
    os_version: str
    os_arch: str
    cpu: CPUInfo
    ram_total_gb: float
    ram_available_gb: float
    ram_used_percent: float
    ram_speed_mhz: int = 0
    ram_channels: int = 2
    ram_type: str = "DDR4"
    ram_bandwidth_gbps: float = 0.0
    disks: List[DiskInfo] = field(default_factory=list)
    primary_disk: Optional[DiskInfo] = None
    gpus: List[GPUInfo] = field(default_factory=list)
    primary_gpu: Optional[GPUInfo] = None
    gpu_count: int = 0
    total_dedicated_vram_gb: float = 0.0
    cpu_socket_count: int = 1
    hardware_tier: str = "Unknown"
    hardware_tier_tr: str = "Unknown"
    tier_description: str = ""
    total_ai_memory_gb: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class HardwareScanner:
    """Fast in-process hardware detection for Windows with physical drive classification."""

    @staticmethod
    def _lookup_gpu_bandwidth(gpu_name: str, vram_gb: float) -> float:
        GPU_BANDWIDTH_TABLE = {
            # NVIDIA RTX 50 series
            "5090": 1792, "5080": 960, "5070 ti": 896, "5070": 672, "5060 ti": 512, "5060": 384,
            # NVIDIA RTX 40 series
            "4090": 1008, "4080 super": 736, "4080": 717, "4070 ti super": 672,
            "4070 ti": 504, "4070 super": 504, "4070": 504, "4060 ti": 288, "4060": 272,
            # NVIDIA RTX 30 series
            "3090 ti": 1008, "3090": 936, "3080 ti": 912, "3080": 760,
            "3070 ti": 608, "3070": 448, "3060 ti": 448, "3060": 360,
            # NVIDIA RTX 20 series
            "2080 ti": 616, "2080 super": 496, "2080": 448, "2070 super": 448, "2070": 448, "2060": 336,
            # NVIDIA GTX 16 series
            "1660 ti": 288, "1660 super": 336, "1660": 192,
            # AMD Radeon RX 7000
            "7900 xtx": 960, "7900 xt": 800, "7900 gre": 576, "7800 xt": 624, "7700 xt": 432, "7600": 288,
            # AMD Radeon RX 6000
            "6950 xt": 576, "6900 xt": 512, "6800 xt": 512, "6800": 512, "6700 xt": 384, "6600 xt": 256,
            # Intel Arc
            "a770": 560, "a750": 512, "a580": 384, "a380": 192,
            # Professional / Data Center
            "a100": 2039, "h100": 3352, "a6000": 768, "l40": 864, "a40": 696,
            "rtx 6000 ada": 960, "rtx 5000 ada": 768, "rtx 4000 ada": 360,
        }
        name_lower = gpu_name.lower()
        for key in sorted(GPU_BANDWIDTH_TABLE.keys(), key=len, reverse=True):
            if key in name_lower:
                return float(GPU_BANDWIDTH_TABLE[key])
                
        if vram_gb >= 24: return 900.0
        elif vram_gb >= 16: return 600.0
        elif vram_gb >= 12: return 400.0
        elif vram_gb >= 8: return 300.0
        elif vram_gb >= 6: return 200.0
        else: return 150.0

    @staticmethod
    def get_ram_details() -> dict:
        """Detects RAM speed, type, and channel configuration via WMI."""
        speed = 2400
        channels = 2
        ram_type = "DDR4"
        try:
            import win32com.client
            wmi = win32com.client.GetObject(r"winmgmts:\\.\root\cimv2")
            modules = wmi.ExecQuery("SELECT ConfiguredClockSpeed, SMBIOSMemoryType, MemoryType FROM Win32_PhysicalMemory")
            
            stick_count = 0
            speeds = []
            types = []
            
            for m in modules:
                stick_count += 1
                try:
                    s = int(getattr(m, "ConfiguredClockSpeed", 0) or 0)
                    if s > 0:
                        speeds.append(s)
                except:
                    pass
                    
                smbios_type = getattr(m, "SMBIOSMemoryType", 0)
                mem_type = getattr(m, "MemoryType", 0)
                
                if smbios_type == 34: types.append("DDR5")
                elif smbios_type == 26: types.append("DDR4")
                elif smbios_type == 24: types.append("DDR3")
                elif mem_type == 26: types.append("DDR4")
                elif mem_type == 24: types.append("DDR3")
                
            if speeds:
                speed = max(speeds)
            if types:
                ram_type = max(set(types), key=types.count)
                
            if stick_count > 0:
                channels = min(stick_count, 4)
                
        except Exception:
            pass
            
        bw = round((speed * 2 * channels * 8) / 1000, 1)
        
        return {
            "speed_mhz": speed,
            "channels": channels,
            "ram_type": ram_type,
            "bandwidth_gbps": bw
        }

    @staticmethod
    def get_cpu_details() -> CPUInfo:
        cpu_name = platform.processor() or "Unknown CPU"
        arch = platform.machine()
        physical_cores = 4
        logical_cores = 4
        base_ghz = 0.0

        if psutil:
            try:
                physical_cores = psutil.cpu_count(logical=False) or physical_cores
                logical_cores = psutil.cpu_count(logical=True) or logical_cores
                freq = psutil.cpu_freq()
                if freq and freq.max > 0:
                    base_ghz = round(freq.max / 1000.0, 2)
                elif freq and freq.current > 0:
                    base_ghz = round(freq.current / 1000.0, 2)
            except Exception:
                pass

        # Windows Native API for CPU Instructions (IsProcessorFeaturePresent)
        has_avx = False
        has_avx2 = False
        has_avx512 = False
        has_neon = False

        try:
            k32 = ctypes.windll.kernel32
            has_avx = bool(k32.IsProcessorFeaturePresent(25))
            has_avx2 = bool(k32.IsProcessorFeaturePresent(40))
            has_avx512 = bool(k32.IsProcessorFeaturePresent(41))
            has_neon = bool(k32.IsProcessorFeaturePresent(19) or k32.IsProcessorFeaturePresent(29))
        except Exception:
            pass

        # Windows Registry for accurate CPU Brand String and Clock
        try:
            import winreg
            key = winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            )
            try:
                proc_name, _ = winreg.QueryValueEx(key, "ProcessorNameString")
                if proc_name:
                    cpu_name = proc_name.strip()
            except Exception:
                pass

            if base_ghz == 0.0:
                try:
                    mhz, _ = winreg.QueryValueEx(key, "~MHz")
                    if mhz:
                        base_ghz = round(float(mhz) / 1000.0, 2)
                except Exception:
                    pass
            winreg.CloseKey(key)
        except Exception:
            pass

        return CPUInfo(
            name=cpu_name,
            architecture=arch,
            physical_cores=physical_cores,
            logical_cores=logical_cores,
            base_ghz=base_ghz,
            has_avx=has_avx or has_avx2,
            has_avx2=has_avx2,
            has_avx512=has_avx512,
            has_neon=has_neon,
        )

    @staticmethod
    def get_all_disks() -> List[DiskInfo]:
        """Detects all storage drives with NVMe/SSD/HDD physical classification."""
        disks: List[DiskInfo] = []
        if not psutil:
            return disks

        system_drive = os.getenv("SystemDrive", "C:").upper()
        if not system_drive.endswith("\\"):
            system_drive += "\\"

        # Query Windows Storage WMI for physical disk mapping (Drive Letter -> MediaType & BusType)
        drive_media_map: Dict[str, Dict[str, Any]] = {}
        try:
            import pythoncom
            import win32com.client
            pythoncom.CoInitialize()
            wmi_storage = win32com.client.GetObject(r"winmgmts:\\.\root\Microsoft\Windows\Storage")

            pdisks: Dict[str, Dict[str, Any]] = {}
            for p in wmi_storage.ExecQuery("SELECT DeviceId, FriendlyName, MediaType, BusType FROM MSFT_PhysicalDisk"):
                pdisks[str(p.DeviceId)] = {
                    "name": str(getattr(p, "FriendlyName", "Unknown Drive")),
                    "media_type": int(getattr(p, "MediaType", 0) or 0),
                    "bus_type": int(getattr(p, "BusType", 0) or 0),
                }

            for part in wmi_storage.ExecQuery("SELECT DiskNumber, DriveLetter FROM MSFT_Partition WHERE DriveLetter IS NOT NULL"):
                d_let = getattr(part, "DriveLetter", 0)
                if d_let and d_let > 0:
                    letter = chr(d_let) + ":\\"
                    d_num = str(getattr(part, "DiskNumber", 0))
                    drive_media_map[letter.upper()] = pdisks.get(d_num, {})
        except Exception:
            pass

        try:
            partitions = psutil.disk_partitions(all=False)
            seen_mounts = set()

            for part in partitions:
                mount = part.mountpoint
                if not mount or mount.upper() in seen_mounts:
                    continue

                if "cdrom" in part.opts or part.fstype == "":
                    continue

                try:
                    usage = psutil.disk_usage(mount)
                    total_gb = round(usage.total / (1024**3), 2)
                    free_gb = round(usage.free / (1024**3), 2)
                    used_pct = usage.percent

                    if total_gb < 1.0:
                        continue

                    mount_upper = mount.upper()
                    if not mount_upper.endswith("\\"):
                        mount_upper += "\\"

                    is_sys = bool(mount_upper.startswith(system_drive[:2]))

                    info = drive_media_map.get(mount_upper, {})
                    raw_name = info.get("name", "Standard Storage Drive")
                    m_type = info.get("media_type", 0)
                    b_type = info.get("bus_type", 0)

                    # MediaType: 4=SSD, 3=HDD; BusType: 17=NVMe, 11=SATA
                    if (m_type == 4 and b_type == 17) or "nvme" in raw_name.lower():
                        drive_type = "NVMe SSD"
                        speed_rating = "Ultra Fast (NVMe)"
                    elif m_type == 4 or "ssd" in raw_name.lower():
                        drive_type = "SATA SSD"
                        speed_rating = "Fast (SATA SSD)"
                    elif m_type == 3 or "hdd" in raw_name.lower():
                        drive_type = "HDD"
                        speed_rating = "Standard (HDD)"
                    else:
                        drive_type = "SSD/Disk"
                        speed_rating = "Standard"

                    disks.append(
                        DiskInfo(
                            mountpoint=mount_upper,
                            device=part.device,
                            fstype=part.fstype,
                            total_gb=total_gb,
                            free_gb=free_gb,
                            used_percent=used_pct,
                            is_system_drive=is_sys,
                            drive_type=drive_type,
                            drive_model=raw_name,
                            speed_rating=speed_rating,
                            is_best_for_models=False,
                        )
                    )
                    seen_mounts.add(mount_upper)
                except (PermissionError, OSError):
                    continue

            # Smart Model Storage Selection: Prioritize NVMe/SSD over HDD when free space is sufficient (>= 20GB)
            if disks:
                def disk_ai_suitability_score(d: DiskInfo) -> float:
                    type_score = 150.0 if "NVMe" in d.drive_type else (100.0 if "SSD" in d.drive_type else 20.0)
                    cap_score = min(120.0, d.free_gb * 0.5)

                    if d.free_gb < 15.0:
                        return d.free_gb

                    if "SSD" in d.drive_type and d.free_gb >= 30.0:
                        type_score += 100.0

                    return type_score + cap_score

                best_disk = max(disks, key=disk_ai_suitability_score)
                best_disk.is_best_for_models = True

                if "NVMe" in best_disk.drive_type:
                    best_disk.recommendation_reason = f"Ultra Fast NVMe SSD ({best_disk.free_gb} GB Free - Instant Model Load)"
                elif "SSD" in best_disk.drive_type:
                    best_disk.recommendation_reason = f"Fast SATA SSD ({best_disk.free_gb} GB Free - Smooth Model Load)"
                else:
                    best_disk.recommendation_reason = f"Large Capacity Storage ({best_disk.free_gb} GB Free - HDD)"

        except Exception:
            pass

        return disks

    @staticmethod
    def get_nvidia_gpus_nvml() -> List[GPUInfo]:
        """Detect NVIDIA GPUs via NVML."""
        gpus: List[GPUInfo] = []
        if not HAS_NVML:
            return gpus

        try:
            device_count = pynvml.nvmlDeviceGetCount()
            driver_ver = pynvml.nvmlSystemGetDriverVersion()
            if isinstance(driver_ver, bytes):
                driver_ver = driver_ver.decode("utf-8")

            for i in range(device_count):
                handle = pynvml.nvmlDeviceGetHandleByIndex(i)
                name = pynvml.nvmlDeviceGetName(handle)
                if isinstance(name, bytes):
                    name = name.decode("utf-8")

                mem_info = pynvml.nvmlDeviceGetMemoryInfo(handle)
                vram_total_gb = round(mem_info.total / (1024**3), 2)
                vram_free_gb = round(mem_info.free / (1024**3), 2)

                try:
                    major, minor = pynvml.nvmlDeviceGetCudaComputeCapability(handle)
                    cc = f"{major}.{minor}"
                except Exception:
                    cc = "Available"

                gpus.append(
                    GPUInfo(
                        name=name,
                        vendor="NVIDIA",
                        vram_total_gb=vram_total_gb,
                        vram_free_gb=vram_free_gb,
                        driver_version=str(driver_ver),
                        cuda_available=True,
                        cuda_compute_capability=cc,
                        is_dedicated=True,
                    )
                )
        except Exception:
            pass

        return gpus

    @staticmethod
    def get_wmi_gpus_inprocess() -> List[GPUInfo]:
        """In-process WMI GPU detection with unsigned 32-bit VRAM overflow fix."""
        gpus: List[GPUInfo] = []
        try:
            import pythoncom
            import win32com.client
            pythoncom.CoInitialize()
            wmi_obj = win32com.client.GetObject(r"winmgmts:\\.\root\cimv2")
            items = wmi_obj.ExecQuery("SELECT Name, AdapterRAM, DriverVersion FROM Win32_VideoController")

            for item in items:
                name = getattr(item, "Name", None) or "Unknown GPU"
                lower_name = name.lower()

                if any(x in lower_name for x in ["rdp", "virtual", "remote", "vnc", "citrix", "basic display"]):
                    continue

                raw_ram = getattr(item, "AdapterRAM", 0) or 0
                if raw_ram < 0:
                    raw_ram = (2**32) + raw_ram

                vram_gb = round(float(raw_ram) / (1024**3), 2)
                driver_ver = str(getattr(item, "DriverVersion", "Unknown"))

                if "nvidia" in lower_name or "geforce" in lower_name or "rtx" in lower_name:
                    vendor = "NVIDIA"
                elif "amd" in lower_name or "radeon" in lower_name:
                    vendor = "AMD"
                elif "intel" in lower_name or "arc" in lower_name or "iris" in lower_name:
                    vendor = "Intel"
                else:
                    vendor = "Other"

                is_dedicated = True
                if any(x in lower_name for x in ["uhd", "hd graphics", "iris xe", "vega 7", "vega 8", "vega 6", "radeon graphics", "integrated"]):
                    is_dedicated = False

                gpus.append(
                    GPUInfo(
                        name=name,
                        vendor=vendor,
                        vram_total_gb=vram_gb,
                        vram_free_gb=vram_gb,
                        driver_version=driver_ver,
                        cuda_available=(vendor == "NVIDIA"),
                        is_dedicated=is_dedicated,
                    )
                )
        except Exception:
            pass

        return gpus

    @classmethod
    def get_all_gpus(cls) -> List[GPUInfo]:
        """Detects all GPUs combining NVML and WMI."""
        nvml_gpus = cls.get_nvidia_gpus_nvml()
        wmi_gpus = cls.get_wmi_gpus_inprocess()

        if nvml_gpus:
            combined = list(nvml_gpus)
            for wg in wmi_gpus:
                if wg.vendor != "NVIDIA":
                    combined.append(wg)
            gpus = combined
        else:
            gpus = wmi_gpus
            
        for g in gpus:
            g.memory_bandwidth_gbps = cls._lookup_gpu_bandwidth(g.name, g.vram_total_gb)
            
        return gpus

    @classmethod
    def scan_system(cls) -> SystemSpecs:
        """Performs full system hardware scan."""
        os_name = f"Windows {platform.release()} ({platform.version()})"
        os_ver = platform.version()
        os_arch = platform.machine()

        cpu = cls.get_cpu_details()

        ram_total = 0.0
        ram_avail = 0.0
        ram_used_pct = 0.0
        if psutil:
            try:
                mem = psutil.virtual_memory()
                ram_total = round(mem.total / (1024**3), 2)
                ram_avail = round(mem.available / (1024**3), 2)
                ram_used_pct = mem.percent
            except Exception:
                pass

        ram_details = cls.get_ram_details()

        disks = cls.get_all_disks()
        primary_disk = None
        if disks:
            sys_disks = [d for d in disks if d.is_system_drive]
            primary_disk = sys_disks[0] if sys_disks else disks[0]

        gpus = cls.get_all_gpus()

        primary_gpu = None
        gpu_count = sum(1 for g in gpus if g.is_dedicated)
        total_vram_gb = sum(g.vram_total_gb for g in gpus if g.is_dedicated)

        if gpus:
            def gpu_score(g: GPUInfo):
                vendor_prio = 3 if g.vendor == "NVIDIA" else (2 if g.vendor == "AMD" else 1)
                ded_prio = 2 if g.is_dedicated else 1
                return (ded_prio, vendor_prio, g.vram_total_gb)

            sorted_gpus = sorted(gpus, key=gpu_score, reverse=True)
            primary_gpu = sorted_gpus[0]
            if primary_gpu.memory_bandwidth_gbps == 0.0:
                primary_gpu.memory_bandwidth_gbps = cls._lookup_gpu_bandwidth(primary_gpu.name, primary_gpu.vram_total_gb)

        cpu_sockets = 1
        try:
            import win32com.client
            wmi = win32com.client.GetObject(r"winmgmts:\\.\root\cimv2")
            procs = wmi.ExecQuery("SELECT Name FROM Win32_Processor")
            cpu_sockets = max(1, len(procs))
        except Exception:
            pass

        tier, tier_desc, total_ai_mem = cls._evaluate_hardware_tier(
            cpu, ram_total, primary_gpu, total_vram_gb
        )

        return SystemSpecs(
            os_name=os_name,
            os_version=os_ver,
            os_arch=os_arch,
            cpu=cpu,
            ram_total_gb=ram_total,
            ram_available_gb=ram_avail,
            ram_used_percent=ram_used_pct,
            ram_speed_mhz=ram_details.get("speed_mhz", 0),
            ram_channels=ram_details.get("channels", 2),
            ram_type=ram_details.get("ram_type", "DDR4"),
            ram_bandwidth_gbps=ram_details.get("bandwidth_gbps", 0.0),
            disks=disks,
            primary_disk=primary_disk,
            gpus=gpus,
            primary_gpu=primary_gpu,
            gpu_count=gpu_count,
            total_dedicated_vram_gb=total_vram_gb,
            cpu_socket_count=cpu_sockets,
            hardware_tier=tier,
            hardware_tier_tr=tier,
            tier_description=tier_desc,
            total_ai_memory_gb=total_ai_mem,
        )

    @staticmethod
    def _evaluate_hardware_tier(
        cpu: CPUInfo, ram_gb: float, gpu: Optional[GPUInfo], total_dedicated_vram: float = 0.0
    ) -> tuple[str, str, float]:
        vram = total_dedicated_vram if total_dedicated_vram > 0 else (gpu.vram_total_gb if (gpu and gpu.is_dedicated) else 0.0)
        is_nvidia = bool(gpu and gpu.vendor == "NVIDIA")

        if vram >= 6.0:
            total_ai_mem = vram
        else:
            total_ai_mem = vram + (ram_gb * 0.65)

        if vram >= 24.0 or (is_nvidia and vram >= 20.0):
            tier = "🌟 Monster AI Workstation (24GB+ VRAM)"
            desc = "Capable of running massive 32B and 70B models at maximum speed entirely in VRAM."
        elif vram >= 12.0 or (is_nvidia and vram >= 10.0):
            tier = "🚀 High-End AI Setup (12-16GB VRAM)"
            desc = "Runs 14B and 8B models at ultra-high speed (60-100+ tok/s) with high quantization levels."
        elif vram >= 7.5 or (is_nvidia and vram >= 6.0):
            tier = "⚡ Balanced AI Setup (8GB VRAM - Sweet Spot)"
            desc = "Smoothly executes industry-standard 7B and 8B models with full GPU acceleration."
        elif vram >= 4.0 or ram_gb >= 16.0:
            tier = "⚙️ Entry-to-Mid AI (4-6GB GPU / 16GB RAM)"
            desc = "Blazing fast for 1B-3B models; runs 7B/8B models in hybrid GPU+RAM offload mode."
        else:
            tier = "💻 Basic Level (Pure CPU + RAM)"
            desc = "Optimized for lightweight 1B-3B models running efficiently on CPU AVX2 instructions."

        return tier, desc, round(total_ai_mem, 2)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    specs = HardwareScanner.scan_system()
    print("=== STORAGE DRIVES ===")
    for d in specs.disks:
        star = " ★ [Recommended for AI Models]" if d.is_best_for_models else ""
        print(f"  - {d.mountpoint} [{d.drive_type}] ({d.fstype}): {d.free_gb} GB Free / {d.total_gb} GB Total ({d.used_percent}% Used){star}")
