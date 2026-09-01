"""
Modern Desktop GUI for LocalAI Advisor (v2.0.0 Open-Source Edition)
Features:
- Complete English internationalization.
- Pixel-perfect responsive grid alignment across hardware, storage, and recommendation cards.
- Non-blocking multi-threaded hardware scanner and live Hugging Face sync.
- Zero-lag debounced search with chunk pagination.
- Comprehensive Ollama setup guide & HTML/JSON diagnostic report exporter.
"""

import os
import sys
import json
import threading
import webbrowser
import tkinter as tk
from tkinter import filedialog, messagebox
from typing import Optional, List

import customtkinter as ctk
from PIL import Image

# Internal modules
from hardware_scanner import HardwareScanner, SystemSpecs, DiskInfo
from recommender_engine import (
    RecommenderEngine,
    SystemRecommendationReport,
    ModelRecommendation,
    InferenceMode,
)
from model_database import ModelCategory, AIModel
from online_model_sync import OnlineModelSync


def get_asset_path(filename: str) -> str:
    """Resolves asset paths in both development and PyInstaller bundled environments."""
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        base_path = sys._MEIPASS
    else:
        base_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(base_path, "assets", filename)


class LocalAIAdvisorApp(ctk.CTk):
    """Main Application Window for LocalAI Advisor."""

    def __init__(self):
        super().__init__()

        # Appearance & Theme Configuration
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")

        # Window Settings
        self.title("LocalAI Advisor v2.0.0 - Windows Hardware Diagnostic & Local AI Model Advisor")
        self.geometry("1260x880")
        self.minsize(1120, 760)

        # Set Window Icon
        ico_path = get_asset_path("app_icon.ico")
        if os.path.exists(ico_path):
            try:
                self.iconbitmap(ico_path)
            except Exception:
                pass

        # State
        self.specs: Optional[SystemSpecs] = None
        self.report: Optional[SystemRecommendationReport] = None
        self.current_category_filter: str = "All"
        self.search_query: str = ""
        self.is_scanning: bool = False
        self.is_syncing_online: bool = False
        self.online_status_msg: str = "Built-in Model Catalog"
        self.last_hf_sync_time: Optional[str] = None

        # Search Debounce & Pagination
        self._search_debounce_job = None
        self.catalog_display_limit: int = 25

        # Layout State
        self._responsive_cols = 4
        self._responsive_padx = 24
        self._resize_job = None

        # Layout Setup
        self._create_layout()

        # Bind MouseWheel recursively for smooth scrolling across all child widgets
        self._setup_smooth_scrolling()

        # Initial Non-blocking Scan
        self.after(40, self.perform_system_scan_threaded)
        self.after(3000, self._check_for_updates)
        self.after(5000, self._update_sync_age_display)

    def _calc_responsive_pad(self) -> int:
        """Calculates centered horizontal padding for wide / full-screen displays."""
        try:
            w = self.winfo_width()
            if w <= 1:
                w = 1260
            max_content_w = 1440
            if w > max_content_w + 48:
                return int((w - max_content_w) / 2)
            return max(20, int(w * 0.02))
        except Exception:
            return 24

    def _create_layout(self):
        """Builds top-level layout containers with standardized padding and alignment."""
        # Top Header Bar
        self.header_frame = ctk.CTkFrame(self, height=72, corner_radius=0, fg_color="#111827")
        self.header_frame.pack(fill="x", side="top")
        
        self.header_inner = ctk.CTkFrame(self.header_frame, fg_color="transparent")
        self.header_inner.pack(fill="x", padx=self._calc_responsive_pad())
        self._build_header()

        # Main Scrollable Body
        self.main_container = ctk.CTkScrollableFrame(self, fg_color="#0B0F19", corner_radius=0)
        self.main_container.pack(fill="both", expand=True)

        # Loading Placeholder
        self.loading_frame = ctk.CTkFrame(self.main_container, fg_color="#151D2E", corner_radius=12, border_width=1, border_color="#26354D")
        self.loading_lbl = ctk.CTkLabel(
            self.loading_frame,
            text="⏳ Analyzing CPU, GPU VRAM, System RAM, and Storage Drives...",
            font=ctk.CTkFont(size=14, weight="bold"),
            text_color="#38BDF8",
        )
        self.loading_lbl.pack(padx=24, pady=28)

        # 1. Hardware Summary Section
        self.hardware_section = ctk.CTkFrame(self.main_container, fg_color="transparent")

        # 2. Multi-Disk Storage Section
        self.disks_section = ctk.CTkFrame(self.main_container, fg_color="#151D2E", corner_radius=12, border_width=1, border_color="#26354D")

        # 3. Tier Banner Section
        self.tier_banner = ctk.CTkFrame(self.main_container, fg_color="#151D2E", corner_radius=12, border_width=1, border_color="#26354D")

        # 4. Featured Recommendations Section (Top Picks)
        self.featured_section = ctk.CTkFrame(self.main_container, fg_color="transparent")

        # 5. Catalog / All Models Section
        self.catalog_section = ctk.CTkFrame(self.main_container, fg_color="transparent")

        # Bottom Status Bar
        self.status_bar = ctk.CTkFrame(self, height=32, corner_radius=0, fg_color="#111827")
        self.status_bar.pack(fill="x", side="bottom")
        self._build_status_bar()

    def _setup_smooth_scrolling(self):
        """Configures strict clipping, scrollregion recalculation, and smooth mousewheel handling."""
        self.bind("<Configure>", self._on_window_configure)

        if hasattr(self.main_container, "_parent_canvas"):
            canvas = self.main_container._parent_canvas

            def on_canvas_configure(event):
                try:
                    canvas.configure(scrollregion=canvas.bbox("all"))
                    self.update_idletasks()
                except Exception:
                    pass

            canvas.bind("<Configure>", on_canvas_configure)

            def on_mousewheel(event):
                try:
                    delta = int(-1 * (event.delta / 120))
                    canvas.yview_scroll(delta, "units")
                    self.update_idletasks()
                except Exception:
                    pass

            self.bind_all("<MouseWheel>", on_mousewheel, add="+")

    def _on_window_configure(self, event):
        """Debounced responsive layout adjustment on window resize / maximize."""
        if event.widget == self:
            if self._resize_job:
                self.after_cancel(self._resize_job)
            self._resize_job = self.after(100, self._apply_responsive_layout)

    def _apply_responsive_layout(self):
        """Applies centered margins and responsive column updates across all sections."""
        try:
            pad_x = self._calc_responsive_pad()
            self._responsive_padx = pad_x

            # Update header inner padding
            if hasattr(self, 'header_inner'):
                self.header_inner.pack_configure(padx=pad_x)

            if not self.specs or not self.report:
                return

            # Update section horizontal margins to stay centered
            self.hardware_section.pack_configure(padx=pad_x)
            self.disks_section.pack_configure(padx=pad_x)
            self.tier_banner.pack_configure(padx=pad_x)
            self.featured_section.pack_configure(padx=pad_x)
            self.catalog_section.pack_configure(padx=pad_x)
            self._sync_scroll_bounds()
        except Exception:
            pass

    def _build_header(self):
        """Builds the top header with logo, title, and action buttons."""
        title_box = ctk.CTkFrame(self.header_inner, fg_color="transparent")
        title_box.pack(side="left", pady=10)

        # Logo Image
        logo_path = get_asset_path("logo.png")
        if os.path.exists(logo_path):
            try:
                pil_img = Image.open(logo_path)
                logo_ctk = ctk.CTkImage(light_image=pil_img, dark_image=pil_img, size=(46, 46))
                logo_lbl = ctk.CTkLabel(title_box, text="", image=logo_ctk)
                logo_lbl.pack(side="left", padx=(0, 12))
            except Exception:
                ctk.CTkLabel(title_box, text="🧠", font=ctk.CTkFont(size=28)).pack(side="left", padx=(0, 10))
        else:
            ctk.CTkLabel(title_box, text="🧠", font=ctk.CTkFont(size=28)).pack(side="left", padx=(0, 10))

        text_sub_box = ctk.CTkFrame(title_box, fg_color="transparent")
        text_sub_box.pack(side="left")

        title_lbl = ctk.CTkLabel(
            text_sub_box,
            text="LocalAI Advisor",
            font=ctk.CTkFont(size=20, weight="bold"),
            text_color="#F8FAFC",
        )
        title_lbl.pack(anchor="w")

        sub_lbl = ctk.CTkLabel(
            text_sub_box,
            text="Windows Hardware Diagnostic & Local AI Model Advisor",
            font=ctk.CTkFont(size=11),
            text_color="#94A3B8",
        )
        sub_lbl.pack(anchor="w")

        # Action Buttons
        btn_box = ctk.CTkFrame(self.header_inner, fg_color="transparent")
        btn_box.pack(side="right", pady=12)

        # Online Sync Button
        self.btn_sync_online = ctk.CTkButton(
            btn_box,
            text="🌐 Sync Hugging Face",
            width=155,
            height=36,
            fg_color="#7C3AED",
            hover_color="#6D28D9",
            font=ctk.CTkFont(size=11, weight="bold"),
            command=self.sync_models_online_threaded,
        )
        self.btn_sync_online.pack(side="left", padx=4)

        # Rescan Hardware
        self.btn_rescan = ctk.CTkButton(
            btn_box,
            text="🔄 Scan Hardware",
            width=130,
            height=36,
            fg_color="#2563EB",
            hover_color="#1D4ED8",
            font=ctk.CTkFont(size=11, weight="bold"),
            command=self.perform_system_scan_threaded,
        )
        self.btn_rescan.pack(side="left", padx=4)

        # Export Report
        self.btn_export = ctk.CTkButton(
            btn_box,
            text="📄 Export Report",
            width=125,
            height=36,
            fg_color="#1E293B",
            hover_color="#334155",
            border_width=1,
            border_color="#334155",
            font=ctk.CTkFont(size=11, weight="bold"),
            command=self.export_report_html,
        )
        self.btn_export.pack(side="left", padx=4)

        # Ollama Guide
        self.btn_ollama_guide = ctk.CTkButton(
            btn_box,
            text="🚀 Ollama Setup Guide",
            width=145,
            height=36,
            fg_color="#0D9488",
            hover_color="#0F766E",
            font=ctk.CTkFont(size=11, weight="bold"),
            command=self.show_ollama_guide,
        )
        self.btn_ollama_guide.pack(side="left", padx=4)

    def _build_status_bar(self):
        """Bottom status bar with version and feedback."""
        self.status_lbl = ctk.CTkLabel(
            self.status_bar,
            text="Ready",
            font=ctk.CTkFont(size=11),
            text_color="#94A3B8",
        )
        self.status_lbl.pack(side="left", padx=20, pady=4)

        self.online_lbl = ctk.CTkLabel(
            self.status_bar,
            text=f"🌐 {self.online_status_msg} | v2.0.0 Open-Source Edition",
            font=ctk.CTkFont(size=11),
            text_color="#64748B",
        )
        self.online_lbl.pack(side="right", padx=20, pady=4)

    def perform_system_scan_threaded(self):
        """Runs hardware diagnostic scan in a background thread."""
        if self.is_scanning:
            return
        self.is_scanning = True
        self.btn_rescan.configure(state="disabled", text="⏳ Scanning...")
        self.status_lbl.configure(text="⏳ Scanning CPU, GPU, RAM, and Storage Drives...")

        pad_x = self._calc_responsive_pad()
        self.loading_frame.pack(fill="x", padx=pad_x, pady=30)
        self.hardware_section.pack_forget()
        self.disks_section.pack_forget()
        self.tier_banner.pack_forget()
        self.featured_section.pack_forget()
        self.catalog_section.pack_forget()
        self.update_idletasks()

        def scan_worker():
            try:
                specs = HardwareScanner.scan_system()
                # Auto-sync from HF if cache is stale (>30 min) or missing
                cache_age = OnlineModelSync.get_cache_age_minutes()
                if cache_age > 30:
                    try:
                        models, sync_msg, sync_ts = OnlineModelSync.fetch_latest_models(timeout=8)
                        self.last_hf_sync_time = sync_ts
                    except Exception:
                        models = OnlineModelSync.load_cached_models()
                else:
                    models = OnlineModelSync.load_cached_models()
                report = RecommenderEngine.evaluate_system(specs, models)
                self.after(0, lambda: self._on_scan_success(specs, report))
            except Exception as e:
                self.after(0, lambda err=str(e): self._on_scan_failure(err))

        threading.Thread(target=scan_worker, daemon=True).start()

    def sync_models_online_threaded(self):
        """Fetches trending LLMs from Hugging Face API in background thread."""
        if self.is_syncing_online:
            return
        self.is_syncing_online = True
        self.btn_sync_online.configure(state="disabled", text="⏳ Syncing...")
        self.status_lbl.configure(text="🌐 Fetching latest trending models from Hugging Face API...")

        def sync_worker():
            try:
                models, msg, sync_timestamp = OnlineModelSync.fetch_latest_models(timeout=8)
                self.last_hf_sync_time = sync_timestamp
                if self.specs:
                    report = RecommenderEngine.evaluate_system(self.specs, models)
                else:
                    report = self.report
                self.after(0, lambda: self._on_sync_success(report, msg, len(models)))
            except Exception as e:
                self.after(0, lambda err=str(e): self._on_sync_failure(err))

        threading.Thread(target=sync_worker, daemon=True).start()

    def _on_sync_success(self, report: SystemRecommendationReport, msg: str, count: int):
        self.is_syncing_online = False
        self.btn_sync_online.configure(state="normal", text="🌐 Sync Hugging Face")
        self.report = report
        self.online_status_msg = f"Hugging Face Live ({count} Models)"
        self.online_lbl.configure(text=f"🌐 {self.online_status_msg} | v2.0.0 Open-Source Edition")
        self.status_lbl.configure(text=f"✅ {msg}")
        self._render_featured_section()
        self._render_catalog_section()
        messagebox.showinfo("Hugging Face Sync", f"Success!\n{msg}\nTotal {count} models matched with your hardware specs.")

    def _on_sync_failure(self, err: str):
        self.is_syncing_online = False
        self.btn_sync_online.configure(state="normal", text="🌐 Sync Hugging Face")
        self.status_lbl.configure(text=f"⚠️ Online sync failed: {err}")

    def _on_scan_success(self, specs: SystemSpecs, report: SystemRecommendationReport):
        self.specs = specs
        self.report = report
        self.is_scanning = False
        self.btn_rescan.configure(state="normal", text="🔄 Scan Hardware")

        pad_x = self._calc_responsive_pad()
        self._responsive_padx = pad_x

        self.loading_frame.pack_forget()
        self.hardware_section.pack(fill="x", padx=pad_x, pady=(16, 8))
        self.disks_section.pack(fill="x", padx=pad_x, pady=(0, 12))
        self.tier_banner.pack(fill="x", padx=pad_x, pady=(0, 14))
        self.featured_section.pack(fill="x", padx=pad_x, pady=(0, 14))
        self.catalog_section.pack(fill="x", padx=pad_x, pady=(0, 24))

        self._render_all()
        self.status_lbl.configure(text=f"✅ Hardware scan complete. {len(self.specs.disks)} drives and {len(self.report.all_recommendations)} models analyzed.")

    def _on_scan_failure(self, error_msg: str):
        self.is_scanning = False
        self.btn_rescan.configure(state="normal", text="🔄 Scan Hardware")
        self.loading_lbl.configure(text=f"❌ Scan failed: {error_msg}")
        self.status_lbl.configure(text="❌ Hardware scan failed.")
        messagebox.showerror("Scan Error", f"An error occurred during hardware detection:\n{error_msg}")

    def _render_all(self):
        """Renders all sections with aligned layout and forced redraw sync."""
        self._render_hardware_cards()
        self._render_disks_section()
        self._render_tier_banner()
        self._render_featured_section()
        self._render_catalog_section()
        self._sync_scroll_bounds()

    def _sync_scroll_bounds(self):
        """Synchronizes canvas scroll region to eliminate clipping and visual artifacts."""
        self.update_idletasks()
        if hasattr(self.main_container, "_parent_canvas"):
            try:
                canvas = self.main_container._parent_canvas
                bbox = canvas.bbox("all")
                if bbox:
                    canvas.configure(scrollregion=bbox)
            except Exception:
                pass

    def _render_hardware_cards(self):
        """Renders 4 hardware cards with pixel-perfect 4-column alignment."""
        for widget in self.hardware_section.winfo_children():
            widget.destroy()
        self.hardware_section.update_idletasks()

        self.hardware_section.columnconfigure((0, 1, 2, 3), weight=1, uniform="aligned_col")

        specs = self.specs
        gpu = specs.primary_gpu

        # Card 1: CPU
        cpu_frame = ctk.CTkFrame(self.hardware_section, fg_color="#151D2E", corner_radius=10, border_width=1, border_color="#26354D")
        cpu_frame.grid(row=0, column=0, padx=4, pady=4, sticky="nsew")
        self._create_card_header(cpu_frame, "💻 PROCESSOR (CPU)", "#38BDF8")
        ctk.CTkLabel(cpu_frame, text=specs.cpu.name, font=ctk.CTkFont(size=12, weight="bold"), wraplength=320, text_color="#F8FAFC", justify="left").pack(anchor="w", padx=14, pady=(2, 4))
        
        avx_text = "AVX2 Support: Enabled ✅" if specs.cpu.has_avx2 else "AVX2 Support: None ⚠️"
        avx_color = "#10B981" if specs.cpu.has_avx2 else "#F59E0B"
        ctk.CTkLabel(cpu_frame, text=f"{specs.cpu.physical_cores} Cores / {specs.cpu.logical_cores} Threads", font=ctk.CTkFont(size=11), text_color="#94A3B8").pack(anchor="w", padx=14)
        ctk.CTkLabel(cpu_frame, text=avx_text, font=ctk.CTkFont(size=11, weight="bold"), text_color=avx_color).pack(anchor="w", padx=14, pady=(2, 10))

        # Card 2: GPU
        gpu_frame = ctk.CTkFrame(self.hardware_section, fg_color="#151D2E", corner_radius=10, border_width=1, border_color="#26354D")
        gpu_frame.grid(row=0, column=1, padx=4, pady=4, sticky="nsew")
        self._create_card_header(gpu_frame, "🎮 GRAPHICS CARD (GPU)", "#A855F7")
        
        gpu_name = gpu.name if gpu else "No Dedicated GPU Found"
        gpu_vram = f"{gpu.vram_total_gb} GB VRAM" if gpu else "0 GB (Shared)"
        ctk.CTkLabel(gpu_frame, text=gpu_name, font=ctk.CTkFont(size=12, weight="bold"), wraplength=320, text_color="#F8FAFC", justify="left").pack(anchor="w", padx=14, pady=(2, 4))
        ctk.CTkLabel(gpu_frame, text=f"Dedicated VRAM: {gpu_vram}", font=ctk.CTkFont(size=11, weight="bold"), text_color="#C084FC").pack(anchor="w", padx=14)
        vendor_text = f"Driver: {gpu.driver_version}" if gpu else "Integrated Graphics"
        ctk.CTkLabel(gpu_frame, text=vendor_text, font=ctk.CTkFont(size=11), text_color="#94A3B8").pack(anchor="w", padx=14, pady=(2, 4))
        if specs.gpu_count > 1:
            ctk.CTkLabel(gpu_frame, text=f"Multi-GPU: {specs.gpu_count} GPUs ({specs.total_dedicated_vram_gb:.1f} GB Total)", font=ctk.CTkFont(size=11, weight="bold"), text_color="#10B981").pack(anchor="w", padx=14, pady=(0, 6))

        # Card 3: RAM
        ram_frame = ctk.CTkFrame(self.hardware_section, fg_color="#151D2E", corner_radius=10, border_width=1, border_color="#26354D")
        ram_frame.grid(row=0, column=2, padx=4, pady=4, sticky="nsew")
        self._create_card_header(ram_frame, "⚡ SYSTEM MEMORY (RAM)", "#34D399")
        ctk.CTkLabel(ram_frame, text=f"{specs.ram_total_gb} GB Total", font=ctk.CTkFont(size=13, weight="bold"), text_color="#F8FAFC").pack(anchor="w", padx=14, pady=(2, 2))
        ctk.CTkLabel(ram_frame, text=f"Available Free: {specs.ram_available_gb} GB", font=ctk.CTkFont(size=11, weight="bold"), text_color="#6EE7B7").pack(anchor="w", padx=14)
        ctk.CTkLabel(ram_frame, text=f"{specs.ram_type} @ {specs.ram_speed_mhz} MHz ({specs.ram_bandwidth_gbps:.1f} GB/s)", font=ctk.CTkFont(size=11), text_color="#94A3B8").pack(anchor="w", padx=14)
        
        progress = ctk.CTkProgressBar(ram_frame, height=6, progress_color="#10B981", fg_color="#1E293B")
        progress.pack(fill="x", padx=14, pady=(6, 10))
        progress.set(specs.ram_used_percent / 100.0)

        # Card 4: Primary Storage Summary
        disk_frame = ctk.CTkFrame(self.hardware_section, fg_color="#151D2E", corner_radius=10, border_width=1, border_color="#26354D")
        disk_frame.grid(row=0, column=3, padx=4, pady=4, sticky="nsew")
        
        pri_d = specs.primary_disk
        pri_title = f"💾 SYSTEM DRIVE ({pri_d.mountpoint if pri_d else 'C:'})"
        self._create_card_header(disk_frame, pri_title, "#FBBF24")
        
        if pri_d:
            ctk.CTkLabel(disk_frame, text=f"{pri_d.free_gb} GB Free [{pri_d.drive_type}]", font=ctk.CTkFont(size=13, weight="bold"), text_color="#F8FAFC").pack(anchor="w", padx=14, pady=(2, 2))
            ctk.CTkLabel(disk_frame, text=f"Total: {pri_d.total_gb} GB ({pri_d.fstype})", font=ctk.CTkFont(size=11), text_color="#94A3B8").pack(anchor="w", padx=14)
            disk_bar = ctk.CTkProgressBar(disk_frame, height=6, progress_color="#F59E0B", fg_color="#1E293B")
            disk_bar.pack(fill="x", padx=14, pady=(6, 10))
            disk_bar.set(pri_d.used_percent / 100.0)
        else:
            ctk.CTkLabel(disk_frame, text="No Drive Detected", font=ctk.CTkFont(size=12)).pack(padx=14, pady=10)

    def _render_disks_section(self):
        """Renders multi-disk storage bar with perfect alignment to outer grids."""
        for widget in self.disks_section.winfo_children():
            widget.destroy()
        self.disks_section.update_idletasks()

        content = ctk.CTkFrame(self.disks_section, fg_color="transparent")
        content.pack(fill="x", padx=16, pady=12)

        hdr_row = ctk.CTkFrame(content, fg_color="transparent")
        hdr_row.pack(fill="x", pady=(0, 8))

        ctk.CTkLabel(
            hdr_row,
            text="💽 STORAGE DRIVES & AI DISK SELECTION",
            font=ctk.CTkFont(size=13, weight="bold"),
            text_color="#FBBF24",
        ).pack(side="left")

        ctk.CTkLabel(
            hdr_row,
            text=f"{len(self.specs.disks)} Storage Volume{'s' if len(self.specs.disks) > 1 else ''} Detected",
            font=ctk.CTkFont(size=11),
            text_color="#94A3B8",
        ).pack(side="right")

        # Disks Grid
        d_grid = ctk.CTkFrame(content, fg_color="transparent")
        d_grid.pack(fill="x")
        
        disk_count = len(self.specs.disks)
        cols = min(disk_count, 4) if disk_count > 0 else 1
        d_grid.columnconfigure(list(range(cols)), weight=1, uniform="disk_uniform_col")

        for idx, d in enumerate(self.specs.disks):
            row = idx // cols
            col = idx % cols
            border_c = "#10B981" if d.is_best_for_models else "#26354D"
            bg_c = "#0E1524"
            d_box = ctk.CTkFrame(d_grid, fg_color=bg_c, corner_radius=8, border_width=1, border_color=border_c)
            d_box.grid(row=row, column=col, padx=4, pady=4, sticky="nsew")

            top = ctk.CTkFrame(d_box, fg_color="transparent")
            top.pack(fill="x", padx=12, pady=(8, 2))

            ctk.CTkLabel(top, text=f"📁 Drive {d.mountpoint} [{d.drive_type}]", font=ctk.CTkFont(size=13, weight="bold"), text_color="#F8FAFC").pack(side="left")
            if d.is_best_for_models:
                badge_text = "⭐ Recommended (NVMe)" if "NVMe" in d.drive_type else ("⭐ Recommended (SSD)" if "SSD" in d.drive_type else "⭐ Largest Free Space")
                ctk.CTkLabel(top, text=badge_text, font=ctk.CTkFont(size=10, weight="bold"), text_color="#10B981", fg_color="#064E3B", corner_radius=4, padx=6).pack(side="right")
            elif d.is_system_drive:
                ctk.CTkLabel(top, text="Windows System (C:)", font=ctk.CTkFont(size=10), text_color="#94A3B8").pack(side="right")

            # Details
            ctk.CTkLabel(
                d_box,
                text=f"{d.drive_model} • {d.speed_rating}",
                font=ctk.CTkFont(size=10),
                text_color="#94A3B8",
            ).pack(anchor="w", padx=12)

            ctk.CTkLabel(
                d_box,
                text=f"Free: {d.free_gb} GB / {d.total_gb} GB ({d.used_percent}% Used)",
                font=ctk.CTkFont(size=11),
                text_color="#CBD5E1",
            ).pack(anchor="w", padx=12, pady=(2, 4))

            p = ctk.CTkProgressBar(d_box, height=5, progress_color="#10B981" if d.free_gb > 40 else "#F59E0B", fg_color="#1E293B")
            p.pack(fill="x", padx=12, pady=(0, 8))
            p.set(d.used_percent / 100.0)

    def _create_card_header(self, parent, title: str, color: str):
        hdr = ctk.CTkFrame(parent, fg_color="transparent")
        hdr.pack(fill="x", padx=14, pady=(10, 4))
        ctk.CTkLabel(hdr, text=title, font=ctk.CTkFont(size=11, weight="bold"), text_color=color).pack(side="left")

    def _render_tier_banner(self):
        """Renders the AI capability tier banner with clean borders."""
        for widget in self.tier_banner.winfo_children():
            widget.destroy()
        self.tier_banner.update_idletasks()

        content = ctk.CTkFrame(self.tier_banner, fg_color="transparent")
        content.pack(fill="x", padx=18, pady=12)

        top_row = ctk.CTkFrame(content, fg_color="transparent")
        top_row.pack(fill="x")

        tier_badge = ctk.CTkLabel(
            top_row,
            text=f"HARDWARE TIER: {self.specs.hardware_tier}",
            font=ctk.CTkFont(size=14, weight="bold"),
            text_color="#38BDF8",
        )
        tier_badge.pack(side="left")

        ai_mem_lbl = ctk.CTkLabel(
            top_row,
            text=f"AI Memory Pool: ~{self.specs.total_ai_memory_gb} GB",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color="#A78BFA",
        )
        ai_mem_lbl.pack(side="right")

        desc_lbl = ctk.CTkLabel(
            content,
            text=self.specs.tier_description,
            font=ctk.CTkFont(size=12),
            text_color="#CBD5E1",
            justify="left",
        )
        desc_lbl.pack(anchor="w", pady=(4, 0))

    def _render_featured_section(self):
        """Renders top recommendation cards with pixel-perfect 4-column alignment."""
        for widget in self.featured_section.winfo_children():
            widget.destroy()
        self.featured_section.update_idletasks()

        hdr = ctk.CTkFrame(self.featured_section, fg_color="transparent")
        hdr.pack(fill="x", pady=(0, 6))

        ctk.CTkLabel(
            hdr,
            text="⭐ FEATURED MODEL RECOMMENDATIONS",
            font=ctk.CTkFont(size=14, weight="bold"),
            text_color="#F8FAFC",
        ).pack(side="left")

        sub = ctk.CTkLabel(
            hdr,
            text="Tailored to your GPU VRAM, Memory Bandwidth, and CPU Architecture",
            font=ctk.CTkFont(size=11),
            text_color="#94A3B8",
        )
        sub.pack(side="left", padx=10)

        grid_frame = ctk.CTkFrame(self.featured_section, fg_color="transparent")
        grid_frame.pack(fill="x")

        featured_cards_data = [
            ("⚡ ULTRA FAST", self.report.speed_champion, "#0284C7", "#38BDF8", "Zero latency, instantaneous stream"),
            ("⚖️ SWEET SPOT", self.report.sweet_spot, "#10B981", "#34D399", "Best daily driver for quality & speed"),
            ("🧠 DEEP REASONING", self.report.max_intelligence, "#8B5CF6", "#C084FC", "Chain of thought (CoT) & logic proofs"),
            ("💻 CODING & DEV", self.report.best_coder, "#EA580C", "#FB923C", "Advanced code synthesis & bug hunting"),
        ]

        active_cards = [data for data in featured_cards_data if data[1]]
        cols = min(len(active_cards), 4) if active_cards else 1
        grid_frame.columnconfigure(list(range(cols)), weight=1, uniform="aligned_col")

        for idx, (title, rec, border_col, accent_col, tagline) in enumerate(active_cards):
            r = idx // cols
            c = idx % cols
            self._build_featured_card(grid_frame, r, c, title, rec, border_col, accent_col, tagline)

    def _build_featured_card(self, parent, row: int, col: int, title: str, rec: ModelRecommendation, border_col: str, accent_col: str, tagline: str):
        card = ctk.CTkFrame(
            parent,
            fg_color="#151D2E",
            corner_radius=12,
            border_width=2,
            border_color=border_col,
        )
        card.grid(row=row, column=col, padx=4, pady=4, sticky="nsew")

        top_pill = ctk.CTkFrame(card, fg_color=border_col, height=24, corner_radius=6)
        top_pill.pack(fill="x", padx=8, pady=(8, 4))
        ctk.CTkLabel(top_pill, text=title, font=ctk.CTkFont(size=10, weight="bold"), text_color="#FFFFFF").pack(pady=2)

        name_text = rec.model.name
        year = rec.model.release_year or 2024
        name_text += f" ({year})"
        if rec.model.is_moe:
            name_text += " [MoE]"

        ctk.CTkLabel(
            card,
            text=name_text,
            font=ctk.CTkFont(size=13, weight="bold"),
            text_color="#F8FAFC",
            wraplength=340,
        ).pack(anchor="w", padx=10, pady=(4, 1))

        ctk.CTkLabel(
            card,
            text=f"{rec.model.author} • {rec.selected_quant.quant_name}",
            font=ctk.CTkFont(size=11),
            text_color="#94A3B8",
        ).pack(anchor="w", padx=10)

        ctk.CTkLabel(
            card,
            text=tagline,
            font=ctk.CTkFont(size=10, slant="italic"),
            text_color="#CBD5E1",
            wraplength=340,
            justify="left",
        ).pack(anchor="w", padx=10, pady=(2, 6))

        metrics = ctk.CTkFrame(card, fg_color="#0E1524", corner_radius=8)
        metrics.pack(fill="x", padx=8, pady=(0, 8))

        m1 = ctk.CTkFrame(metrics, fg_color="transparent")
        m1.pack(fill="x", padx=8, pady=2)
        ctk.CTkLabel(m1, text="Estimated Speed:", font=ctk.CTkFont(size=10), text_color="#94A3B8").pack(side="left")
        ctk.CTkLabel(m1, text=rec.estimated_speed_tps, font=ctk.CTkFont(size=10, weight="bold"), text_color=accent_col).pack(side="right")

        m2 = ctk.CTkFrame(metrics, fg_color="transparent")
        m2.pack(fill="x", padx=8, pady=2)
        ctk.CTkLabel(m2, text="Inference Mode:", font=ctk.CTkFont(size=10), text_color="#94A3B8").pack(side="left")
        ctk.CTkLabel(m2, text=rec.badge_label, font=ctk.CTkFont(size=10, weight="bold"), text_color="#E2E8F0").pack(side="right")

        m3 = ctk.CTkFrame(metrics, fg_color="transparent")
        m3.pack(fill="x", padx=8, pady=2)
        ctk.CTkLabel(m3, text="Required Memory:", font=ctk.CTkFont(size=10), text_color="#94A3B8").pack(side="left")
        ctk.CTkLabel(m3, text=f"~{rec.vram_needed_gb:.1f} GB", font=ctk.CTkFont(size=10, weight="bold"), text_color="#F59E0B").pack(side="right")

        cmd_btn = ctk.CTkButton(
            card,
            text=f"📋 {rec.model.ollama_run_cmd}",
            font=ctk.CTkFont(size=10, weight="bold"),
            fg_color="#1E293B",
            hover_color="#334155",
            border_width=1,
            border_color="#334155",
            height=30,
            command=lambda cmd=rec.model.ollama_run_cmd: self.copy_to_clipboard(cmd),
        )
        cmd_btn.pack(fill="x", padx=8, pady=(0, 8))

    def _render_catalog_section(self):
        """Renders the catalog header, category tabs, and search bar."""
        for widget in self.catalog_section.winfo_children():
            widget.destroy()
        self.catalog_section.update_idletasks()

        top_bar = ctk.CTkFrame(self.catalog_section, fg_color="transparent")
        top_bar.pack(fill="x", pady=(6, 8))

        self.catalog_title_lbl = ctk.CTkLabel(
            top_bar,
            text=f"📚 ALL COMPATIBLE MODELS ({len(self.report.all_recommendations)} Listed)",
            font=ctk.CTkFont(size=14, weight="bold"),
            text_color="#F8FAFC",
        )
        self.catalog_title_lbl.pack(side="left")

        search_frame = ctk.CTkFrame(top_bar, fg_color="transparent")
        search_frame.pack(side="right")

        self.search_entry = ctk.CTkEntry(
            search_frame,
            placeholder_text="Search models (Llama, Qwen, DeepSeek, 8B)...",
            width=290,
            height=32,
            fg_color="#151D2E",
            border_color="#26354D",
        )
        self.search_entry.pack(side="left", padx=(0, 6))
        self.search_entry.bind("<KeyRelease>", self._on_search_key_press)

        tabs_frame = ctk.CTkFrame(self.catalog_section, fg_color="#151D2E", height=38, corner_radius=8, border_width=1, border_color="#26354D")
        tabs_frame.pack(fill="x", pady=(0, 8))

        categories = [
            ("All", "All"),
            ("General Chat", ModelCategory.GENERAL.value),
            ("Deep Reasoning (R1)", ModelCategory.REASONING.value),
            ("Coding & Dev", ModelCategory.CODING.value),
            ("Vision & Multimodal", ModelCategory.VISION.value),
            ("Ultra Lightweight", ModelCategory.LIGHTWEIGHT.value),
            ("Uncensored", ModelCategory.UNCENSORED.value),
        ]

        for label, val in categories:
            btn = ctk.CTkButton(
                tabs_frame,
                text=label,
                height=28,
                fg_color="#2563EB" if self.current_category_filter == val else "transparent",
                hover_color="#1D4ED8",
                text_color="#FFFFFF" if self.current_category_filter == val else "#94A3B8",
                font=ctk.CTkFont(size=11, weight="bold" if self.current_category_filter == val else "normal"),
                command=lambda v=val: self._set_category_filter(v),
            )
            btn.pack(side="left", padx=4, pady=4)

        # Filter controls row
        filter_row = ctk.CTkFrame(self.catalog_section, fg_color="transparent")
        filter_row.pack(fill="x", padx=0, pady=(4, 8))

        # Uncensored toggle
        if not hasattr(self, 'show_uncensored_var'):
            self.show_uncensored_var = ctk.BooleanVar(value=True)  # Show all by default
        uncensored_switch = ctk.CTkSwitch(
            filter_row,
            text="Show Uncensored Models",
            variable=self.show_uncensored_var,
            font=ctk.CTkFont(size=11),
            text_color="#94A3B8",
            command=self._apply_filters,
            onvalue=True,
            offvalue=False,
        )
        uncensored_switch.pack(side="left", padx=(0, 20))

        # Date range filter
        if not hasattr(self, 'date_filter_var'):
            self.date_filter_var = ctk.StringVar(value="All Time")
        date_menu = ctk.CTkOptionMenu(
            filter_row,
            values=["All Time", "Last 1 Month", "Last 6 Months", "Last 1 Year"],
            variable=self.date_filter_var,
            font=ctk.CTkFont(size=11),
            fg_color="#1E293B",
            button_color="#334155",
            button_hover_color="#475569",
            dropdown_fg_color="#1E293B",
            width=140,
            command=lambda _: self._apply_filters(),
        )
        date_menu.pack(side="left", padx=4)

        self.rows_container = ctk.CTkFrame(self.catalog_section, fg_color="transparent")
        self.rows_container.pack(fill="x")

        self._populate_model_rows()

    def _on_search_key_press(self, event=None):
        if self._search_debounce_job:
            self.after_cancel(self._search_debounce_job)
        self._search_debounce_job = self.after(200, self._execute_search)

    def _execute_search(self):
        self.search_query = self.search_entry.get().strip().lower()
        self.catalog_display_limit = 25
        self._populate_model_rows()

    def _apply_filters(self):
        self.catalog_display_limit = 25
        self._populate_model_rows()

    def _set_category_filter(self, category_val: str):
        self.current_category_filter = category_val
        self.catalog_display_limit = 25
        self._render_catalog_section()

    def _load_more_models(self):
        self.catalog_display_limit += 25
        self._populate_model_rows()

    def _populate_model_rows(self):
        """Cleans existing rows and renders paginated cards with forced geometry update."""
        for widget in self.rows_container.winfo_children():
            widget.destroy()
        self.rows_container.update_idletasks()

        filtered: List[ModelRecommendation] = []
        for rec in self.report.all_recommendations:
            if self.current_category_filter != "All":
                if rec.model.category.value != self.current_category_filter:
                    continue
            if self.search_query:
                combined_text = f"{rec.model.name} {rec.model.author} {rec.model.description} {rec.selected_quant.quant_name}".lower()
                if self.search_query not in combined_text:
                    continue
            filtered.append(rec)

        if hasattr(self, 'show_uncensored_var') and not self.show_uncensored_var.get():
            filtered = [r for r in filtered if not r.model.is_uncensored]

        if hasattr(self, 'date_filter_var'):
            date_val = self.date_filter_var.get()
            if date_val != "All Time":
                from datetime import datetime, timedelta
                now = datetime.now()
                if date_val == "Last 1 Month":
                    cutoff = now - timedelta(days=30)
                elif date_val == "Last 6 Months":
                    cutoff = now - timedelta(days=180)
                elif date_val == "Last 1 Year":
                    cutoff = now - timedelta(days=365)
                else:
                    cutoff = None
                if cutoff:
                    cutoff_str = cutoff.strftime('%Y-%m-%d')
                    def model_matches_date(r):
                        # 1. Check last_modified_iso
                        if r.model.last_modified_iso:
                            try:
                                iso_str = str(r.model.last_modified_iso)[:10]
                                if iso_str >= cutoff_str:
                                    return True
                            except Exception:
                                pass
                        # 2. Check created_at_iso
                        if r.model.created_at_iso:
                            try:
                                iso_str = str(r.model.created_at_iso)[:10]
                                if iso_str >= cutoff_str:
                                    return True
                            except Exception:
                                pass
                        # 3. Check release_year
                        if r.model.release_year:
                            if r.model.release_year >= cutoff.year:
                                return True
                        return False

                    filtered = [r for r in filtered if model_matches_date(r)]

        if not filtered:
            no_res = ctk.CTkFrame(self.rows_container, fg_color="#151D2E", corner_radius=10, border_width=1, border_color="#26354D")
            no_res.pack(fill="x", pady=20)
            ctk.CTkLabel(no_res, text="🔍 No models found matching your search criteria.", font=ctk.CTkFont(size=13), text_color="#94A3B8").pack(pady=20)
            self._sync_scroll_bounds()
            return

        chunk = filtered[:self.catalog_display_limit]
        for rec in chunk:
            self._build_model_row(rec)

        if len(filtered) > self.catalog_display_limit:
            more_frame = ctk.CTkFrame(self.rows_container, fg_color="transparent")
            more_frame.pack(fill="x", pady=10)
            remaining = len(filtered) - self.catalog_display_limit
            btn_more = ctk.CTkButton(
                more_frame,
                text=f"⬇️ Load More Models ({remaining} Remaining)",
                height=34,
                fg_color="#1E293B",
                hover_color="#334155",
                border_width=1,
                border_color="#334155",
                font=ctk.CTkFont(size=11, weight="bold"),
                command=self._load_more_models,
            )
            btn_more.pack(pady=4)

        self._sync_scroll_bounds()

    def _build_model_row(self, rec: ModelRecommendation):
        row = ctk.CTkFrame(
            self.rows_container,
            fg_color="#151D2E",
            corner_radius=10,
            border_width=1,
            border_color="#26354D",
        )
        row.pack(fill="x", pady=4)

        left_box = ctk.CTkFrame(row, fg_color="transparent")
        left_box.pack(side="left", fill="both", expand=True, padx=14, pady=8)

        title_row = ctk.CTkFrame(left_box, fg_color="transparent")
        title_row.pack(fill="x")

        score_badge = ctk.CTkLabel(
            title_row,
            text=f"{rec.fit_score}% FIT",
            font=ctk.CTkFont(size=10, weight="bold"),
            fg_color=rec.status_color,
            text_color="#FFFFFF",
            corner_radius=6,
            width=65,
            height=20,
        )
        score_badge.pack(side="left", padx=(0, 8))

        display_name = rec.model.name
        year = rec.model.release_year or 2024
        display_name += f" ({year})"
        if rec.model.is_moe:
            display_name += " [MoE]"

        ctk.CTkLabel(
            title_row,
            text=display_name,
            font=ctk.CTkFont(size=13, weight="bold"),
            text_color="#F8FAFC",
        ).pack(side="left", padx=(0, 8))

        ctk.CTkLabel(
            title_row,
            text=f"({rec.model.author} • {rec.selected_quant.quant_name})",
            font=ctk.CTkFont(size=11),
            text_color="#94A3B8",
        ).pack(side="left")

        # Multi-language rating, downloads, likes
        meta_str = "🌐 " + ("★" * rec.model.multilingual_score)
        if rec.model.downloads > 0:
            if rec.model.downloads >= 1_000_000:
                dl_str = f"{rec.model.downloads / 1_000_000:.1f}M"
            elif rec.model.downloads >= 1000:
                dl_str = f"{rec.model.downloads / 1000:.0f}k"
            else:
                dl_str = str(rec.model.downloads)
            meta_str += f"  •  📥 {dl_str}"
        if rec.model.likes > 0:
            meta_str += f"  •  ❤️ {rec.model.likes}"

        ctk.CTkLabel(
            title_row,
            text=meta_str,
            font=ctk.CTkFont(size=11),
            text_color="#FBBF24",
        ).pack(side="left", padx=(10, 0))

        # Model Description
        ctk.CTkLabel(
            left_box,
            text=rec.model.description,
            font=ctk.CTkFont(size=11),
            text_color="#CBD5E1",
            justify="left",
            wraplength=1050,
        ).pack(anchor="w", pady=(2, 2))

        tags_row = ctk.CTkFrame(left_box, fg_color="transparent")
        tags_row.pack(fill="x", pady=(2, 0))

        ctk.CTkLabel(
            tags_row,
            text=rec.badge_label,
            font=ctk.CTkFont(size=10, weight="bold"),
            text_color="#38BDF8",
        ).pack(side="left", padx=(0, 10))

        ctk.CTkLabel(
            tags_row,
            text=f"⚡ Speed: {rec.estimated_speed_tps}",
            font=ctk.CTkFont(size=10, weight="bold"),
            text_color="#34D399",
        ).pack(side="left", padx=(0, 10))

        ctk.CTkLabel(
            tags_row,
            text=f"💾 Memory: ~{rec.vram_needed_gb:.1f} GB VRAM / {rec.ram_needed_gb:.1f} GB RAM",
            font=ctk.CTkFont(size=10),
            text_color="#F59E0B",
        ).pack(side="left", padx=(0, 10))

        right_box = ctk.CTkFrame(row, fg_color="transparent")
        right_box.pack(side="right", padx=14, pady=8)

        compare_btn = ctk.CTkButton(
            right_box,
            text="📊 Compare & Details",
            width=140,
            height=26,
            fg_color="#10B981",
            hover_color="#059669",
            font=ctk.CTkFont(size=11, weight="bold"),
            command=lambda r=rec: self.show_model_comparison_modal(r),
        )
        compare_btn.pack(side="top", pady=2)

        copy_btn = ctk.CTkButton(
            right_box,
            text="📋 Ollama Command",
            width=140,
            height=26,
            fg_color="#2563EB",
            hover_color="#1D4ED8",
            font=ctk.CTkFont(size=11),
            command=lambda cmd=rec.model.ollama_run_cmd: self.copy_to_clipboard(cmd),
        )
        copy_btn.pack(side="top", pady=2)

        hf_repo = rec.model.huggingface_repo
        hf_url = f"https://huggingface.co/{hf_repo}" if "/" in hf_repo else f"https://huggingface.co/models?search={hf_repo}"
        hf_btn = ctk.CTkButton(
            right_box,
            text="🌐 Hugging Face GGUF",
            width=140,
            height=22,
            fg_color="#1E293B",
            hover_color="#334155",
            border_width=1,
            border_color="#334155",
            font=ctk.CTkFont(size=10),
            command=lambda u=hf_url: webbrowser.open(u),
        )
        hf_btn.pack(side="top", pady=2)

    def show_model_comparison_modal(self, rec: ModelRecommendation):
        """Displays a rich, side-by-side hardware comparison and benchmark modal for the selected model."""
        modal = ctk.CTkToplevel(self)
        modal.title(f"Model Diagnostic & Hardware Comparison: {rec.model.name}")
        modal.geometry("740x620")
        modal.minsize(680, 520)
        modal.transient(self)
        modal.grab_set()

        scroll = ctk.CTkScrollableFrame(modal, fg_color="#0B0F19")
        scroll.pack(fill="both", expand=True, padx=16, pady=16)

        # Header Title & Fit Score Banner
        header = ctk.CTkFrame(scroll, fg_color="#151D2E", corner_radius=10, border_width=2, border_color=rec.status_color)
        header.pack(fill="x", pady=(0, 12))

        header_top = ctk.CTkFrame(header, fg_color="transparent")
        header_top.pack(fill="x", padx=16, pady=(12, 4))

        year_str = f" ({rec.model.release_year})" if rec.model.release_year else ""
        moe_str = " [MoE]" if rec.model.is_moe else ""
        ctk.CTkLabel(
            header_top,
            text=f"{rec.model.name}{year_str}{moe_str}",
            font=ctk.CTkFont(size=18, weight="bold"),
            text_color="#F8FAFC",
        ).pack(side="left")

        ctk.CTkLabel(
            header_top,
            text=f"{rec.fit_score}% FIT",
            font=ctk.CTkFont(size=12, weight="bold"),
            fg_color=rec.status_color,
            text_color="#FFFFFF",
            corner_radius=6,
            width=80,
            height=24,
        ).pack(side="right")

        ctk.CTkLabel(
            header,
            text=f"By {rec.model.author}  •  Category: {rec.model.category.value}  •  Parameters: ~{rec.model.parameters_b}B",
            font=ctk.CTkFont(size=11),
            text_color="#94A3B8",
        ).pack(anchor="w", padx=16, pady=(0, 8))

        ctk.CTkLabel(
            header,
            text=rec.model.description,
            font=ctk.CTkFont(size=11),
            text_color="#CBD5E1",
            wraplength=660,
            justify="left",
        ).pack(anchor="w", padx=16, pady=(0, 12))

        # Hardware vs Model Requirements Comparison
        hw_card = ctk.CTkFrame(scroll, fg_color="#151D2E", corner_radius=10, border_width=1, border_color="#26354D")
        hw_card.pack(fill="x", pady=6)

        ctk.CTkLabel(hw_card, text="🖥️ Hardware & Performance Compatibility", font=ctk.CTkFont(size=13, weight="bold"), text_color="#38BDF8").pack(anchor="w", padx=14, pady=(10, 6))

        hw_grid = ctk.CTkFrame(hw_card, fg_color="#0E1524", corner_radius=8)
        hw_grid.pack(fill="x", padx=14, pady=(0, 12))

        # Metric rows
        metrics = [
            ("⚡ Estimated Throughput:", rec.estimated_speed_tps, "#34D399"),
            ("🎮 Inference Mode:", rec.inference_mode.value, "#38BDF8"),
            ("🎯 Recommended Quantization:", f"{rec.selected_quant.quant_name} ({rec.selected_quant.file_size_gb:.1f} GB)", "#FBBF24"),
            ("💾 Minimum VRAM Required:", f"{rec.vram_needed_gb:.1f} GB (Your System: {self.specs.primary_gpu.vram_gb:.1f} GB Dedicated)", "#E2E8F0"),
            ("🧠 System RAM Required:", f"{rec.ram_needed_gb:.1f} GB (Your System: {self.specs.total_ram_gb:.1f} GB Total)", "#E2E8F0"),
        ]

        for label, val, col in metrics:
            row_f = ctk.CTkFrame(hw_grid, fg_color="transparent")
            row_f.pack(fill="x", padx=12, pady=3)
            ctk.CTkLabel(row_f, text=label, font=ctk.CTkFont(size=11), text_color="#94A3B8").pack(side="left")
            ctk.CTkLabel(row_f, text=val, font=ctk.CTkFont(size=11, weight="bold"), text_color=col).pack(side="right")

        # Benchmark Scorecard
        bench_card = ctk.CTkFrame(scroll, fg_color="#151D2E", corner_radius=10, border_width=1, border_color="#26354D")
        bench_card.pack(fill="x", pady=6)

        ctk.CTkLabel(bench_card, text="📊 Benchmark Intelligence Ratings", font=ctk.CTkFont(size=13, weight="bold"), text_color="#38BDF8").pack(anchor="w", padx=14, pady=(10, 6))

        bench_grid = ctk.CTkFrame(bench_card, fg_color="#0E1524", corner_radius=8)
        bench_grid.pack(fill="x", padx=14, pady=(0, 12))

        benchmarks = [
            ("💻 Coding & Software Engineering:", f"{rec.model.coding_score} / 10", "#38BDF8"),
            ("🧠 Math & Deep Reasoning:", f"{rec.model.reasoning_score} / 10", "#A855F7"),
            ("💬 General Knowledge & Chat:", f"{rec.model.general_score} / 10", "#10B981"),
            ("🌐 Multilingual & Turkish:", "★" * rec.model.multilingual_score + f" ({rec.model.multilingual_score}/5)", "#FBBF24"),
        ]

        for label, val, col in benchmarks:
            row_f = ctk.CTkFrame(bench_grid, fg_color="transparent")
            row_f.pack(fill="x", padx=12, pady=3)
            ctk.CTkLabel(row_f, text=label, font=ctk.CTkFont(size=11), text_color="#94A3B8").pack(side="left")
            ctk.CTkLabel(row_f, text=val, font=ctk.CTkFont(size=11, weight="bold"), text_color=col).pack(side="right")

        # Available Quantization Profiles Table
        if rec.model.quant_profiles:
            q_card = ctk.CTkFrame(scroll, fg_color="#151D2E", corner_radius=10, border_width=1, border_color="#26354D")
            q_card.pack(fill="x", pady=6)

            ctk.CTkLabel(q_card, text="📦 Quantization Variants (GGUF Precision Comparison)", font=ctk.CTkFont(size=13, weight="bold"), text_color="#38BDF8").pack(anchor="w", padx=14, pady=(10, 6))

            for q_name, q in rec.model.quant_profiles.items():
                q_row = ctk.CTkFrame(q_card, fg_color="#0E1524", corner_radius=6)
                q_row.pack(fill="x", padx=14, pady=3)
                is_selected = (q_name == rec.selected_quant.quant_name)
                badge_col = "#10B981" if is_selected else "#475569"

                q_top = ctk.CTkFrame(q_row, fg_color="transparent")
                q_top.pack(fill="x", padx=10, pady=(6, 2))
                ctk.CTkLabel(q_top, text=f"Profile {q.quant_name}" + (" (Recommended)" if is_selected else ""), font=ctk.CTkFont(size=11, weight="bold"), text_color=badge_col).pack(side="left")
                ctk.CTkLabel(q_top, text=f"{q.file_size_gb:.1f} GB Disk | ~{q.min_vram_gb_4k:.1f} GB VRAM | Quality: {q.quality_score}/10", font=ctk.CTkFont(size=10), text_color="#94A3B8").pack(side="right")
                if q.description:
                    ctk.CTkLabel(q_row, text=q.description, font=ctk.CTkFont(size=10), text_color="#CBD5E1").pack(anchor="w", padx=10, pady=(0, 6))

        # Action Buttons Row
        action_row = ctk.CTkFrame(scroll, fg_color="transparent")
        action_row.pack(fill="x", pady=(12, 0))

        ctk.CTkButton(
            action_row,
            text="📋 Copy Ollama Command",
            height=32,
            fg_color="#2563EB",
            hover_color="#1D4ED8",
            font=ctk.CTkFont(size=11, weight="bold"),
            command=lambda cmd=rec.model.ollama_run_cmd: self.copy_to_clipboard(cmd),
        ).pack(side="left", padx=(0, 8))

        hf_url = f"https://huggingface.co/{rec.model.huggingface_repo}" if "/" in rec.model.huggingface_repo else f"https://huggingface.co/models?search={rec.model.huggingface_repo}"
        ctk.CTkButton(
            action_row,
            text="🌐 Open Hugging Face",
            height=32,
            fg_color="#1E293B",
            hover_color="#334155",
            border_width=1,
            border_color="#334155",
            font=ctk.CTkFont(size=11),
            command=lambda u=hf_url: webbrowser.open(u),
        ).pack(side="left", padx=4)

        ctk.CTkButton(
            action_row,
            text="Close",
            width=90,
            height=32,
            fg_color="#334155",
            hover_color="#475569",
            font=ctk.CTkFont(size=11),
            command=modal.destroy,
        ).pack(side="right")

    def copy_to_clipboard(self, text: str):
        self.clipboard_clear()
        self.clipboard_append(text)
        self.update()
        self.status_lbl.configure(text=f"📋 Copied to clipboard: '{text}'")

    def show_ollama_guide(self):
        guide_win = ctk.CTkToplevel(self)
        guide_win.title("Ollama Local Model Setup Guide")
        guide_win.geometry("640x560")
        guide_win.minsize(580, 480)
        guide_win.transient(self)
        guide_win.grab_set()

        scroll = ctk.CTkScrollableFrame(guide_win, fg_color="#0B0F19")
        scroll.pack(fill="both", expand=True, padx=16, pady=16)

        ctk.CTkLabel(
            scroll,
            text="🚀 Run Local AI Models in 3 Simple Steps",
            font=ctk.CTkFont(size=18, weight="bold"),
            text_color="#F8FAFC",
        ).pack(anchor="w", pady=(0, 12))

        steps = [
            ("Step 1: Download & Install Ollama", "Ollama is the easiest runtime to manage and serve local LLMs on Windows with native GPU acceleration.", "🌐 Visit ollama.com", "https://ollama.com/download/windows"),
            ("Step 2: Copy the Recommended Run Command", "Click the '📋 Ollama Command' button on any model recommended for your hardware in LocalAI Advisor.", None, None),
            ("Step 3: Run in PowerShell or Command Prompt", "Open Windows PowerShell or CMD, paste the copied command, and hit Enter. Ollama will automatically download and start the model.", None, None),
        ]

        for title, desc, btn_text, btn_url in steps:
            box = ctk.CTkFrame(scroll, fg_color="#151D2E", corner_radius=10, border_width=1, border_color="#26354D")
            box.pack(fill="x", pady=6)
            ctk.CTkLabel(box, text=title, font=ctk.CTkFont(size=14, weight="bold"), text_color="#38BDF8").pack(anchor="w", padx=14, pady=(10, 4))
            ctk.CTkLabel(box, text=desc, font=ctk.CTkFont(size=11), text_color="#CBD5E1", wraplength=520, justify="left").pack(anchor="w", padx=14, pady=(0, 10))
            if btn_text and btn_url:
                ctk.CTkButton(
                    box,
                    text=btn_text,
                    fg_color="#2563EB",
                    hover_color="#1D4ED8",
                    height=28,
                    command=lambda u=btn_url: webbrowser.open(u),
                ).pack(anchor="w", padx=14, pady=(0, 10))

        # Tip for disk drive storage
        if self.specs and len(self.specs.disks) > 1:
            best_d = [d for d in self.specs.disks if d.is_best_for_models]
            if best_d:
                d_tip = ctk.CTkFrame(scroll, fg_color="#151D2E", corner_radius=10, border_width=1, border_color="#10B981")
                d_tip.pack(fill="x", pady=6)
                ctk.CTkLabel(d_tip, text=f"💡 Pro Tip: Storing Models on Drive {best_d[0].mountpoint} ({best_d[0].drive_type})", font=ctk.CTkFont(size=13, weight="bold"), text_color="#34D399").pack(anchor="w", padx=14, pady=(10, 4))
                ctk.CTkLabel(d_tip, text=f"Ollama defaults to C: drive. To store models on your spacious {best_d[0].mountpoint} ({best_d[0].free_gb} GB Free) drive, set Windows Environment Variable: OLLAMA_MODELS = {best_d[0].mountpoint}ollama_models", font=ctk.CTkFont(size=11), text_color="#CBD5E1", wraplength=520, justify="left").pack(anchor="w", padx=14, pady=(0, 10))

    def export_report_html(self):
        if not self.specs or not self.report:
            return

        file_path = filedialog.asksaveasfilename(
            defaultextension=".html",
            filetypes=[("HTML Report", "*.html"), ("JSON Data", "*.json"), ("All Files", "*.*")],
            title="Export LocalAI Advisor Diagnostic Report",
            initialfile="LocalAI_Hardware_and_Model_Report.html",
        )
        if not file_path:
            return

        if file_path.endswith(".json"):
            with open(file_path, "w", encoding="utf-8") as f:
                json.dump({
                    "system_specs": self.specs.to_dict(),
                    "recommendations": [r.to_dict() for r in self.report.all_recommendations],
                }, f, indent=2, ensure_ascii=False)
            messagebox.showinfo("Report Exported", f"JSON data successfully exported to:\n{file_path}")
            return

        # HTML
        disks_html = "".join([
            f"<li><strong>{d.mountpoint} [{d.drive_type}] ({d.fstype}):</strong> {d.free_gb} GB Free / {d.total_gb} GB {'(⭐ Recommended Storage Volume)' if d.is_best_for_models else ''} - <small>{d.drive_model}</small></li>"
            for d in self.specs.disks
        ])

        html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>LocalAI Advisor Hardware & Model Report</title>
    <style>
        body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; background: #0b0f19; color: #f8fafc; margin: 0; padding: 32px; }}
        .container {{ max-width: 1080px; margin: 0 auto; }}
        h1 {{ color: #38bdf8; border-bottom: 2px solid #26354d; padding-bottom: 12px; }}
        .card {{ background: #151d2e; border-radius: 10px; padding: 18px; margin-bottom: 16px; border: 1px solid #26354d; }}
        .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 14px; margin-bottom: 20px; }}
        .badge {{ display: inline-block; padding: 4px 10px; border-radius: 6px; font-weight: bold; font-size: 12px; }}
        table {{ width: 100%; border-collapse: collapse; margin-top: 10px; }}
        th, td {{ padding: 10px; text-align: left; border-bottom: 1px solid #26354d; }}
        th {{ background: #0e1524; color: #94a3b8; }}
        code {{ background: #0e1524; padding: 3px 6px; border-radius: 4px; color: #38bdf8; font-family: Consolas, monospace; }}
    </style>
</head>
<body>
<div class="container">
    <h1>🧠 LocalAI Advisor - Hardware & Model Diagnostic Report</h1>
    <h2>💻 System Hardware Overview</h2>
    <div class="grid">
        <div class="card">
            <strong>Processor (CPU):</strong><br>
            {self.specs.cpu.name}<br>
            <small>{self.specs.cpu.physical_cores} Cores / {self.specs.cpu.logical_cores} Threads | AVX2: {'Yes' if self.specs.cpu.has_avx2 else 'No'}</small>
        </div>
        <div class="card">
            <strong>Graphics Card (GPU):</strong><br>
            {self.specs.primary_gpu.name if self.specs.primary_gpu else 'No Dedicated GPU'}<br>
            <small>VRAM: {self.specs.primary_gpu.vram_total_gb if self.specs.primary_gpu else 0} GB</small>
        </div>
        <div class="card">
            <strong>System RAM:</strong><br>
            {self.specs.ram_total_gb} GB Total (Free: {self.specs.ram_available_gb} GB)
        </div>
        <div class="card">
            <strong>Hardware Capability Tier:</strong><br>
            <span class="badge" style="background:#2563eb;color:white;">{self.specs.hardware_tier}</span>
        </div>
    </div>

    <h2>💽 Storage Volumes</h2>
    <div class="card">
        <ul>{disks_html}</ul>
    </div>

    <h2>⭐ Compatible Model Recommendations ({len(self.report.all_recommendations)} Models)</h2>
    <div class="card">
        <table>
            <thead>
                <tr>
                    <th>Model</th>
                    <th>Fit</th>
                    <th>Mode</th>
                    <th>Est. Speed</th>
                    <th>Required Memory</th>
                    <th>Ollama Run Command</th>
                </tr>
            </thead>
            <tbody>
"""
        for r in self.report.all_recommendations:
            html += f"""
                <tr>
                    <td><strong>{r.model.name}</strong> ({r.model.author} • {r.selected_quant.quant_name})</td>
                    <td><span class="badge" style="background:{r.status_color};color:white;">{r.fit_score}%</span></td>
                    <td>{r.badge_label}</td>
                    <td><strong>{r.estimated_speed_tps}</strong></td>
                    <td>{r.vram_needed_gb:.1f} GB VRAM / {r.ram_needed_gb:.1f} GB RAM</td>
                    <td><code>{r.model.ollama_run_cmd}</code></td>
                </tr>
"""
        html += """
            </tbody>
        </table>
    </div>
</div>
</body>
</html>
"""
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(html)
        messagebox.showinfo("Report Exported", f"HTML report successfully exported to:\n{file_path}")

    def _update_sync_age_display(self):
        """Updates the sync age display in the status bar every 60 seconds."""
        try:
            if self.last_hf_sync_time:
                from datetime import datetime
                dt = datetime.fromisoformat(self.last_hf_sync_time)
                elapsed_min = int((datetime.now() - dt).total_seconds() / 60)
                if elapsed_min < 1:
                    age_str = "just now"
                elif elapsed_min < 60:
                    age_str = f"{elapsed_min} min ago"
                else:
                    age_str = f"{elapsed_min // 60}h {elapsed_min % 60}m ago"
                self.online_lbl.configure(text=f"🌐 Last synced: {age_str} | v2.0.0")
            else:
                cache_age = OnlineModelSync.get_cache_age_minutes()
                if cache_age < float('inf'):
                    age_min = int(cache_age)
                    self.online_lbl.configure(text=f"🌐 Cached ({age_min} min old) | v2.0.0")
        except Exception:
            pass
        self.after(60000, self._update_sync_age_display)

    def _check_for_updates(self):
        """Checks GitHub Releases API for newer versions (non-blocking)."""
        def check_worker():
            try:
                import urllib.request
                import json
                url = "https://api.github.com/repos/keplerTR/LocalAI-Advisor/releases/latest"
                req = urllib.request.Request(url, headers={"User-Agent": "LocalAI-Advisor/2.0.0"})
                with urllib.request.urlopen(req, timeout=5) as resp:
                    data = json.loads(resp.read().decode('utf-8'))
                    latest_tag = data.get('tag_name', '')
                    current = 'v2.0.0'
                    if latest_tag and latest_tag != current and latest_tag > current:
                        html_url = data.get('html_url', '')
                        self.after(0, lambda: self._show_update_banner(latest_tag, html_url))
            except Exception:
                pass  # Silently fail
        threading.Thread(target=check_worker, daemon=True).start()

    def _show_update_banner(self, version, url):
        """Shows a subtle update available banner."""
        banner = ctk.CTkFrame(self.main_container, fg_color="#1E3A5F", corner_radius=8, border_width=1, border_color="#3B82F6")
        banner.pack(fill="x", padx=24, pady=(8, 0), before=self.hardware_section)
        inner = ctk.CTkFrame(banner, fg_color="transparent")
        inner.pack(fill="x", padx=16, pady=8)
        ctk.CTkLabel(inner, text=f"🔔 New version {version} available!", 
                     font=ctk.CTkFont(size=12, weight="bold"), text_color="#38BDF8").pack(side="left")
        ctk.CTkButton(inner, text="Download", width=80, height=28,
                      fg_color="#2563EB", hover_color="#1D4ED8",
                      font=ctk.CTkFont(size=11),
                      command=lambda: webbrowser.open(url)).pack(side="right")


def launch_gui():
    app = LocalAIAdvisorApp()
    app.mainloop()


if __name__ == "__main__":
    launch_gui()
