"""
Modern Desktop GUI for LocalAI Advisor
Features:
- Precision scroll rendering with clean canvas clearing, strict viewport clipping, and forced IDLE tasks synchronization.
- Multi-Disk Storage Engine (NVMe SSD > SATA SSD > HDD speed prioritization).
- Dynamic Online Model Sync with Hugging Face & Ollama APIs.
- Non-blocking multi-threaded scanning and debounced search filtering.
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
        self.title("LocalAI Advisor - Windows Yerel Yapay Zeka Donanım & Model Danışmanı")
        self.geometry("1240x860")
        self.minsize(1100, 740)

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
        self.current_category_filter: str = "Tümü"
        self.search_query: str = ""
        self.is_scanning: bool = False
        self.is_syncing_online: bool = False
        self.online_status_msg: str = "Dahili Model Veritabanı"

        # Search Debounce & Pagination
        self._search_debounce_job = None
        self.catalog_display_limit: int = 25

        # Layout Setup
        self._create_layout()

        # Bind MouseWheel recursively for ultra-smooth scrolling across all widgets
        self._setup_smooth_scrolling()

        # Initial Non-blocking Scan
        self.after(40, self.perform_system_scan_threaded)

    def _create_layout(self):
        """Builds top-level layout containers."""
        # Top Header Bar
        self.header_frame = ctk.CTkFrame(self, height=72, corner_radius=0, fg_color="#1E293B")
        self.header_frame.pack(fill="x", side="top")
        self._build_header()

        # Main Scrollable Body
        self.main_container = ctk.CTkScrollableFrame(self, fg_color="#0F172A", corner_radius=0)
        self.main_container.pack(fill="both", expand=True)

        # Loading Placeholder
        self.loading_frame = ctk.CTkFrame(self.main_container, fg_color="#1E293B", corner_radius=12)
        self.loading_lbl = ctk.CTkLabel(
            self.loading_frame,
            text="⏳ Donanımınız, diskleriniz ve AI bellek sınırlarınız taranıyor...",
            font=ctk.CTkFont(size=14, weight="bold"),
            text_color="#38BDF8",
        )
        self.loading_lbl.pack(padx=20, pady=24)

        # 1. Hardware Summary Section
        self.hardware_section = ctk.CTkFrame(self.main_container, fg_color="transparent")

        # 2. Multi-Disk Storage Section
        self.disks_section = ctk.CTkFrame(self.main_container, fg_color="#1E293B", corner_radius=12, border_width=1, border_color="#334155")

        # 3. Tier Banner Section
        self.tier_banner = ctk.CTkFrame(self.main_container, fg_color="#1E293B", corner_radius=12, border_width=1, border_color="#334155")

        # 4. Featured Recommendations Section
        self.featured_section = ctk.CTkFrame(self.main_container, fg_color="transparent")

        # 5. Catalog / All Models Section
        self.catalog_section = ctk.CTkFrame(self.main_container, fg_color="transparent")

        # Bottom Status Bar
        self.status_bar = ctk.CTkFrame(self, height=32, corner_radius=0, fg_color="#1E293B")
        self.status_bar.pack(fill="x", side="bottom")
        self._build_status_bar()

    def _setup_smooth_scrolling(self):
        """Configures strict clipping, scrollregion recalculation, and smooth mousewheel handling."""
        if hasattr(self.main_container, "_parent_canvas"):
            canvas = self.main_container._parent_canvas

            def on_canvas_configure(event):
                # Ensure the scrollable interior window width matches the visible canvas (strict clipping)
                try:
                    canvas.configure(scrollregion=canvas.bbox("all"))
                    self.update_idletasks()
                except Exception:
                    pass

            canvas.bind("<Configure>", on_canvas_configure)

            # Global mousewheel binding for smooth responsive scrolling on Windows
            def on_mousewheel(event):
                try:
                    # Windows delta is typically multiples of 120
                    delta = int(-1 * (event.delta / 120))
                    canvas.yview_scroll(delta, "units")
                    self.update_idletasks()
                except Exception:
                    pass

            self.bind_all("<MouseWheel>", on_mousewheel, add="+")

    def _build_header(self):
        """Builds the top header with logo, title, and action buttons."""
        title_box = ctk.CTkFrame(self.header_frame, fg_color="transparent")
        title_box.pack(side="left", padx=16, pady=10)

        # Logo Image
        logo_path = get_asset_path("logo.png")
        if os.path.exists(logo_path):
            try:
                pil_img = Image.open(logo_path)
                logo_ctk = ctk.CTkImage(light_image=pil_img, dark_image=pil_img, size=(46, 46))
                logo_lbl = ctk.CTkLabel(title_box, text="", image=logo_ctk)
                logo_lbl.pack(side="left", padx=(0, 10))
            except Exception:
                ctk.CTkLabel(title_box, text="🧠", font=ctk.CTkFont(size=28)).pack(side="left", padx=(0, 8))
        else:
            ctk.CTkLabel(title_box, text="🧠", font=ctk.CTkFont(size=28)).pack(side="left", padx=(0, 8))

        text_sub_box = ctk.CTkFrame(title_box, fg_color="transparent")
        text_sub_box.pack(side="left")

        title_lbl = ctk.CTkLabel(
            text_sub_box,
            text="LocalAI Advisor",
            font=ctk.CTkFont(size=19, weight="bold"),
            text_color="#F8FAFC",
        )
        title_lbl.pack(anchor="w")

        sub_lbl = ctk.CTkLabel(
            text_sub_box,
            text="Windows Donanım Analiz & Canlı Model Öneri Danışmanı",
            font=ctk.CTkFont(size=11),
            text_color="#94A3B8",
        )
        sub_lbl.pack(anchor="w")

        # Action Buttons
        btn_box = ctk.CTkFrame(self.header_frame, fg_color="transparent")
        btn_box.pack(side="right", padx=16, pady=12)

        # Online Sync Button
        self.btn_sync_online = ctk.CTkButton(
            btn_box,
            text="🌐 HuggingFace Güncelle",
            width=150,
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
            text="🔄 Donanımı Tara",
            width=120,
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
            text="📄 Raporu Kaydet",
            width=115,
            height=36,
            fg_color="#334155",
            hover_color="#475569",
            font=ctk.CTkFont(size=11, weight="bold"),
            command=self.export_report_html,
        )
        self.btn_export.pack(side="left", padx=4)

        # Ollama Guide
        self.btn_ollama_guide = ctk.CTkButton(
            btn_box,
            text="🚀 Ollama Kılavuzu",
            width=125,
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
            text="Hazırlanıyor...",
            font=ctk.CTkFont(size=11),
            text_color="#94A3B8",
        )
        self.status_lbl.pack(side="left", padx=20, pady=4)

        self.online_lbl = ctk.CTkLabel(
            self.status_bar,
            text=f"🌐 {self.online_status_msg} | v1.2.2 Standalone",
            font=ctk.CTkFont(size=11),
            text_color="#64748B",
        )
        self.online_lbl.pack(side="right", padx=20, pady=4)

    def perform_system_scan_threaded(self):
        """Runs hardware scan in a background thread."""
        if self.is_scanning:
            return
        self.is_scanning = True
        self.btn_rescan.configure(state="disabled", text="⏳ Taranıyor...")
        self.status_lbl.configure(text="⏳ Donanım ve disk özellikleri taranıyor...")

        self.loading_frame.pack(fill="x", padx=24, pady=30)
        self.hardware_section.pack_forget()
        self.disks_section.pack_forget()
        self.tier_banner.pack_forget()
        self.featured_section.pack_forget()
        self.catalog_section.pack_forget()
        self.update_idletasks()

        def scan_worker():
            try:
                specs = HardwareScanner.scan_system()
                models = OnlineModelSync.load_cached_models()
                report = RecommenderEngine.evaluate_system(specs, models)
                self.after(0, lambda: self._on_scan_success(specs, report))
            except Exception as e:
                self.after(0, lambda err=str(e): self._on_scan_failure(err))

        threading.Thread(target=scan_worker, daemon=True).start()

    def sync_models_online_threaded(self):
        """Fetches trending LLMs from Hugging Face API dynamically."""
        if self.is_syncing_online:
            return
        self.is_syncing_online = True
        self.btn_sync_online.configure(state="disabled", text="⏳ Senkronize...")
        self.status_lbl.configure(text="🌐 Hugging Face API'den en yeni LLM modelleri çekiliyor...")

        def sync_worker():
            try:
                models, msg = OnlineModelSync.fetch_latest_models(timeout=8)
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
        self.btn_sync_online.configure(state="normal", text="🌐 HuggingFace Güncelle")
        self.report = report
        self.online_status_msg = f"Hugging Face Canlı ({count} Model)"
        self.online_lbl.configure(text=f"🌐 {self.online_status_msg} | v1.2.2 Standalone")
        self.status_lbl.configure(text=f"✅ {msg}")
        self._render_featured_section()
        self._render_catalog_section()
        messagebox.showinfo("Hugging Face Güncellemesi", f"Başarılı!\n{msg}\nToplam {count} model donanımınızla eşleştirildi.")

    def _on_sync_failure(self, err: str):
        self.is_syncing_online = False
        self.btn_sync_online.configure(state="normal", text="🌐 HuggingFace Güncelle")
        self.status_lbl.configure(text=f"⚠️ Çevrimiçi güncelleme yapılamadı: {err}")

    def _on_scan_success(self, specs: SystemSpecs, report: SystemRecommendationReport):
        self.specs = specs
        self.report = report
        self.is_scanning = False
        self.btn_rescan.configure(state="normal", text="🔄 Donanımı Tara")

        self.loading_frame.pack_forget()
        self.hardware_section.pack(fill="x", padx=24, pady=(18, 10))
        self.disks_section.pack(fill="x", padx=24, pady=(0, 14))
        self.tier_banner.pack(fill="x", padx=24, pady=(0, 16))
        self.featured_section.pack(fill="x", padx=24, pady=(0, 16))
        self.catalog_section.pack(fill="x", padx=24, pady=(0, 24))

        self._render_all()
        self.status_lbl.configure(text=f"✅ Tarama tamamlandı. {len(self.specs.disks)} disk ve {len(self.report.all_recommendations)} model başarıyla analiz edildi.")

    def _on_scan_failure(self, error_msg: str):
        self.is_scanning = False
        self.btn_rescan.configure(state="normal", text="🔄 Donanımı Tara")
        self.loading_lbl.configure(text=f"❌ Tarama sırasında hata oluştu: {error_msg}")
        self.status_lbl.configure(text="❌ Tarama başarısız.")
        messagebox.showerror("Tarama Hatası", f"Donanım taranırken bir hata oluştu:\n{error_msg}")

    def _render_all(self):
        """Cleans and re-renders all sections with forced redraw sync."""
        self._render_hardware_cards()
        self._render_disks_section()
        self._render_tier_banner()
        self._render_featured_section()
        self._render_catalog_section()
        self._sync_scroll_bounds()

    def _sync_scroll_bounds(self):
        """Forces immediate GDI/Tkinter geometry synchronization to eliminate ghost clipping artifacts."""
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
        """Renders 4 modern cards for CPU, GPU, RAM, and Primary Storage with clean clearing."""
        for widget in self.hardware_section.winfo_children():
            widget.destroy()
        self.hardware_section.update_idletasks()

        self.hardware_section.columnconfigure((0, 1, 2, 3), weight=1, uniform="hw_card")

        specs = self.specs
        gpu = specs.primary_gpu

        # Card 1: CPU
        cpu_frame = ctk.CTkFrame(self.hardware_section, fg_color="#1E293B", corner_radius=10, border_width=1, border_color="#334155")
        cpu_frame.grid(row=0, column=0, padx=5, pady=4, sticky="nsew")
        self._create_card_header(cpu_frame, "💻 İŞLEMCİ (CPU)", "#38BDF8")
        ctk.CTkLabel(cpu_frame, text=specs.cpu.name, font=ctk.CTkFont(size=12, weight="bold"), wraplength=220, text_color="#F8FAFC", justify="left").pack(anchor="w", padx=14, pady=(2, 4))
        
        avx_text = "AVX2 Desteği: Var ✅" if specs.cpu.has_avx2 else "AVX2 Desteği: Yok ⚠️"
        avx_color = "#10B981" if specs.cpu.has_avx2 else "#F59E0B"
        ctk.CTkLabel(cpu_frame, text=f"{specs.cpu.physical_cores} Çekirdek / {specs.cpu.logical_cores} İzlek", font=ctk.CTkFont(size=11), text_color="#94A3B8").pack(anchor="w", padx=14)
        ctk.CTkLabel(cpu_frame, text=avx_text, font=ctk.CTkFont(size=11, weight="bold"), text_color=avx_color).pack(anchor="w", padx=14, pady=(2, 10))

        # Card 2: GPU
        gpu_frame = ctk.CTkFrame(self.hardware_section, fg_color="#1E293B", corner_radius=10, border_width=1, border_color="#334155")
        gpu_frame.grid(row=0, column=1, padx=5, pady=4, sticky="nsew")
        self._create_card_header(gpu_frame, "🎮 EKRAN KARTI (GPU)", "#A855F7")
        
        gpu_name = gpu.name if gpu else "Harici GPU Bulunamadı"
        gpu_vram = f"{gpu.vram_total_gb} GB VRAM" if gpu else "0 GB (Paylaşımlı)"
        ctk.CTkLabel(gpu_frame, text=gpu_name, font=ctk.CTkFont(size=12, weight="bold"), wraplength=220, text_color="#F8FAFC", justify="left").pack(anchor="w", padx=14, pady=(2, 4))
        ctk.CTkLabel(gpu_frame, text=f"Ayrılmış VRAM: {gpu_vram}", font=ctk.CTkFont(size=11, weight="bold"), text_color="#C084FC").pack(anchor="w", padx=14)
        vendor_text = f"Sürücü: {gpu.driver_version}" if gpu else "Entegre Grafik"
        ctk.CTkLabel(gpu_frame, text=vendor_text, font=ctk.CTkFont(size=11), text_color="#94A3B8").pack(anchor="w", padx=14, pady=(2, 10))

        # Card 3: RAM
        ram_frame = ctk.CTkFrame(self.hardware_section, fg_color="#1E293B", corner_radius=10, border_width=1, border_color="#334155")
        ram_frame.grid(row=0, column=2, padx=5, pady=4, sticky="nsew")
        self._create_card_header(ram_frame, "⚡ SİSTEM BELLEĞİ (RAM)", "#34D399")
        ctk.CTkLabel(ram_frame, text=f"{specs.ram_total_gb} GB Toplam", font=ctk.CTkFont(size=13, weight="bold"), text_color="#F8FAFC").pack(anchor="w", padx=14, pady=(2, 2))
        ctk.CTkLabel(ram_frame, text=f"Kullanılabilir Boş: {specs.ram_available_gb} GB", font=ctk.CTkFont(size=11, weight="bold"), text_color="#6EE7B7").pack(anchor="w", padx=14)
        
        progress = ctk.CTkProgressBar(ram_frame, height=6, progress_color="#10B981", fg_color="#334155")
        progress.pack(fill="x", padx=14, pady=(6, 10))
        progress.set(specs.ram_used_percent / 100.0)

        # Card 4: Primary Storage Summary
        disk_frame = ctk.CTkFrame(self.hardware_section, fg_color="#1E293B", corner_radius=10, border_width=1, border_color="#334155")
        disk_frame.grid(row=0, column=3, padx=5, pady=4, sticky="nsew")
        
        pri_d = specs.primary_disk
        pri_title = f"💾 SİSTEM DİSKİ ({pri_d.mountpoint if pri_d else 'C:'})"
        self._create_card_header(disk_frame, pri_title, "#FBBF24")
        
        if pri_d:
            ctk.CTkLabel(disk_frame, text=f"{pri_d.free_gb} GB Boş [{pri_d.drive_type}]", font=ctk.CTkFont(size=13, weight="bold"), text_color="#F8FAFC").pack(anchor="w", padx=14, pady=(2, 2))
            ctk.CTkLabel(disk_frame, text=f"Toplam: {pri_d.total_gb} GB ({pri_d.fstype})", font=ctk.CTkFont(size=11), text_color="#94A3B8").pack(anchor="w", padx=14)
            disk_bar = ctk.CTkProgressBar(disk_frame, height=6, progress_color="#F59E0B", fg_color="#334155")
            disk_bar.pack(fill="x", padx=14, pady=(6, 10))
            disk_bar.set(pri_d.used_percent / 100.0)
        else:
            ctk.CTkLabel(disk_frame, text="Disk Bulunamadı", font=ctk.CTkFont(size=12)).pack(padx=14, pady=10)

    def _render_disks_section(self):
        """Renders the multi-disk storage bar with NVMe/SSD tags and clean clearing."""
        for widget in self.disks_section.winfo_children():
            widget.destroy()
        self.disks_section.update_idletasks()

        content = ctk.CTkFrame(self.disks_section, fg_color="transparent")
        content.pack(fill="x", padx=18, pady=12)

        hdr_row = ctk.CTkFrame(content, fg_color="transparent")
        hdr_row.pack(fill="x", pady=(0, 8))

        ctk.CTkLabel(
            hdr_row,
            text="💽 BİLGİSAYARDAKİ TÜM DİSKLER & DEPOLAMA ALANLARI",
            font=ctk.CTkFont(size=13, weight="bold"),
            text_color="#FBBF24",
        ).pack(side="left")

        ctk.CTkLabel(
            hdr_row,
            text=f"Toplam {len(self.specs.disks)} Sürücü Tespit Edildi",
            font=ctk.CTkFont(size=11),
            text_color="#94A3B8",
        ).pack(side="right")

        # Disks Grid
        d_grid = ctk.CTkFrame(content, fg_color="transparent")
        d_grid.pack(fill="x")
        
        cols = max(1, len(self.specs.disks))
        d_grid.columnconfigure(list(range(cols)), weight=1, uniform="disk_col")

        for idx, d in enumerate(self.specs.disks):
            border_c = "#10B981" if d.is_best_for_models else "#334155"
            bg_c = "#0F172A"
            d_box = ctk.CTkFrame(d_grid, fg_color=bg_c, corner_radius=8, border_width=1, border_color=border_c)
            d_box.grid(row=0, column=idx, padx=4, pady=2, sticky="nsew")

            top = ctk.CTkFrame(d_box, fg_color="transparent")
            top.pack(fill="x", padx=10, pady=(8, 2))

            ctk.CTkLabel(top, text=f"📁 Sürücü {d.mountpoint} [{d.drive_type}]", font=ctk.CTkFont(size=13, weight="bold"), text_color="#F8FAFC").pack(side="left")
            if d.is_best_for_models:
                badge_text = "⭐ Önerilen (NVMe)" if "NVMe" in d.drive_type else ("⭐ Önerilen (SSD)" if "SSD" in d.drive_type else "⭐ En Geniş Disk")
                ctk.CTkLabel(top, text=badge_text, font=ctk.CTkFont(size=10, weight="bold"), text_color="#10B981", fg_color="#064E3B", corner_radius=4, padx=6).pack(side="right")
            elif d.is_system_drive:
                ctk.CTkLabel(top, text="Windows (C:)", font=ctk.CTkFont(size=10), text_color="#94A3B8").pack(side="right")

            # Details
            ctk.CTkLabel(
                d_box,
                text=f"{d.drive_model} • {d.speed_rating}",
                font=ctk.CTkFont(size=10),
                text_color="#94A3B8",
            ).pack(anchor="w", padx=10)

            ctk.CTkLabel(
                d_box,
                text=f"Boş Alan: {d.free_gb} GB / {d.total_gb} GB (%{d.used_percent} Dolu)",
                font=ctk.CTkFont(size=11),
                text_color="#CBD5E1",
            ).pack(anchor="w", padx=10, pady=(2, 4))

            p = ctk.CTkProgressBar(d_box, height=5, progress_color="#10B981" if d.free_gb > 40 else "#F59E0B", fg_color="#334155")
            p.pack(fill="x", padx=10, pady=(0, 8))
            p.set(d.used_percent / 100.0)

    def _create_card_header(self, parent, title: str, color: str):
        hdr = ctk.CTkFrame(parent, fg_color="transparent")
        hdr.pack(fill="x", padx=14, pady=(10, 4))
        ctk.CTkLabel(hdr, text=title, font=ctk.CTkFont(size=11, weight="bold"), text_color=color).pack(side="left")

    def _render_tier_banner(self):
        """Renders the AI capability tier banner with clean clearing."""
        for widget in self.tier_banner.winfo_children():
            widget.destroy()
        self.tier_banner.update_idletasks()

        content = ctk.CTkFrame(self.tier_banner, fg_color="transparent")
        content.pack(fill="x", padx=18, pady=12)

        top_row = ctk.CTkFrame(content, fg_color="transparent")
        top_row.pack(fill="x")

        tier_badge = ctk.CTkLabel(
            top_row,
            text=f"DONANIM KATMANI: {self.specs.hardware_tier_tr}",
            font=ctk.CTkFont(size=14, weight="bold"),
            text_color="#38BDF8",
        )
        tier_badge.pack(side="left")

        ai_mem_lbl = ctk.CTkLabel(
            top_row,
            text=f"AI Bellek Havuzu: ~{self.specs.total_ai_memory_gb} GB",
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
        """Renders 4 top recommendation cards with clean clearing."""
        for widget in self.featured_section.winfo_children():
            widget.destroy()
        self.featured_section.update_idletasks()

        hdr = ctk.CTkFrame(self.featured_section, fg_color="transparent")
        hdr.pack(fill="x", pady=(0, 8))

        ctk.CTkLabel(
            hdr,
            text="⭐ ÖNE ÇIKAN SİSTEM TAVSİYELERİ",
            font=ctk.CTkFont(size=14, weight="bold"),
            text_color="#F8FAFC",
        ).pack(side="left")

        sub = ctk.CTkLabel(
            hdr,
            text="Donanımınızın sınırlarına göre seçilmiş 4 ana kategori",
            font=ctk.CTkFont(size=11),
            text_color="#94A3B8",
        )
        sub.pack(side="left", padx=10)

        grid_frame = ctk.CTkFrame(self.featured_section, fg_color="transparent")
        grid_frame.pack(fill="x")
        grid_frame.columnconfigure((0, 1, 2, 3), weight=1, uniform="featured_card")

        featured_cards_data = [
            ("⚡ IŞIK HIZI", self.report.speed_champion, "#0284C7", "#38BDF8", "Sıfır bekleme, anlık akıcı yanıtlar"),
            ("⚖️ EN İYİ DENGE", self.report.sweet_spot, "#10B981", "#34D399", "Tavsiye edilen standart model"),
            ("🧠 DERİN MANTIK", self.report.max_intelligence, "#8B5CF6", "#C084FC", "Düşünce zinciri (CoT) & Akıl yürütme"),
            ("💻 YAZILIM & KOD", self.report.best_coder, "#EA580C", "#FB923C", "Gelişmiş kod üretimi & Hata ayıklama"),
        ]

        for col, (title, rec, border_col, accent_col, tagline) in enumerate(featured_cards_data):
            if rec:
                self._build_featured_card(grid_frame, col, title, rec, border_col, accent_col, tagline)

    def _build_featured_card(self, parent, col: int, title: str, rec: ModelRecommendation, border_col: str, accent_col: str, tagline: str):
        card = ctk.CTkFrame(
            parent,
            fg_color="#1E293B",
            corner_radius=12,
            border_width=2,
            border_color=border_col,
        )
        card.grid(row=0, column=col, padx=4, pady=4, sticky="nsew")

        top_pill = ctk.CTkFrame(card, fg_color=border_col, height=24, corner_radius=6)
        top_pill.pack(fill="x", padx=8, pady=(8, 4))
        ctk.CTkLabel(top_pill, text=title, font=ctk.CTkFont(size=10, weight="bold"), text_color="#FFFFFF").pack(pady=2)

        ctk.CTkLabel(
            card,
            text=rec.model.name,
            font=ctk.CTkFont(size=13, weight="bold"),
            text_color="#F8FAFC",
            wraplength=210,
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
            wraplength=210,
            justify="left",
        ).pack(anchor="w", padx=10, pady=(2, 6))

        metrics = ctk.CTkFrame(card, fg_color="#0F172A", corner_radius=8)
        metrics.pack(fill="x", padx=8, pady=(0, 8))

        m1 = ctk.CTkFrame(metrics, fg_color="transparent")
        m1.pack(fill="x", padx=8, pady=2)
        ctk.CTkLabel(m1, text="Tahmini Hız:", font=ctk.CTkFont(size=10), text_color="#94A3B8").pack(side="left")
        ctk.CTkLabel(m1, text=rec.estimated_speed_tps, font=ctk.CTkFont(size=10, weight="bold"), text_color=accent_col).pack(side="right")

        m2 = ctk.CTkFrame(metrics, fg_color="transparent")
        m2.pack(fill="x", padx=8, pady=2)
        ctk.CTkLabel(m2, text="Çalışma Modu:", font=ctk.CTkFont(size=10), text_color="#94A3B8").pack(side="left")
        ctk.CTkLabel(m2, text=rec.badge_label, font=ctk.CTkFont(size=10, weight="bold"), text_color="#E2E8F0").pack(side="right")

        m3 = ctk.CTkFrame(metrics, fg_color="transparent")
        m3.pack(fill="x", padx=8, pady=2)
        ctk.CTkLabel(m3, text="Gereken Bellek:", font=ctk.CTkFont(size=10), text_color="#94A3B8").pack(side="left")
        ctk.CTkLabel(m3, text=f"~{rec.vram_needed_gb:.1f} GB", font=ctk.CTkFont(size=10, weight="bold"), text_color="#F59E0B").pack(side="right")

        cmd_btn = ctk.CTkButton(
            card,
            text=f"📋 {rec.model.ollama_run_cmd}",
            font=ctk.CTkFont(size=10, weight="bold"),
            fg_color="#334155",
            hover_color="#475569",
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
            text=f"📚 TÜM MODELLER ({len(self.report.all_recommendations)} Model Listeleniyor)",
            font=ctk.CTkFont(size=14, weight="bold"),
            text_color="#F8FAFC",
        )
        self.catalog_title_lbl.pack(side="left")

        search_frame = ctk.CTkFrame(top_bar, fg_color="transparent")
        search_frame.pack(side="right")

        self.search_entry = ctk.CTkEntry(
            search_frame,
            placeholder_text="Model ara (Llama, Qwen, DeepSeek, 8B)...",
            width=280,
            height=32,
            fg_color="#1E293B",
            border_color="#334155",
        )
        self.search_entry.pack(side="left", padx=(0, 6))
        self.search_entry.bind("<KeyRelease>", self._on_search_key_press)

        tabs_frame = ctk.CTkFrame(self.catalog_section, fg_color="#1E293B", height=38, corner_radius=8)
        tabs_frame.pack(fill="x", pady=(0, 8))

        categories = [
            ("Tümü", "Tümü"),
            ("Genel Sohbet", ModelCategory.GENERAL.value),
            ("Derin Mantık (R1)", ModelCategory.REASONING.value),
            ("Kodlama", ModelCategory.CODING.value),
            ("Görsel (Vision)", ModelCategory.VISION.value),
            ("Ultra Hafif", ModelCategory.LIGHTWEIGHT.value),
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

    def _set_category_filter(self, category_val: str):
        self.current_category_filter = category_val
        self.catalog_display_limit = 25
        self._render_catalog_section()

    def _load_more_models(self):
        self.catalog_display_limit += 25
        self._populate_model_rows()

    def _populate_model_rows(self):
        """Cleans existing rows and renders paginated cards with forced geometry update."""
        # 1. Completely delete existing rows and flush pending Tkinter events
        for widget in self.rows_container.winfo_children():
            widget.destroy()
        self.rows_container.update_idletasks()

        filtered: List[ModelRecommendation] = []
        for rec in self.report.all_recommendations:
            if self.current_category_filter != "Tümü":
                if rec.model.category.value != self.current_category_filter:
                    continue
            if self.search_query:
                combined_text = f"{rec.model.name} {rec.model.author} {rec.model.description} {rec.selected_quant.quant_name}".lower()
                if self.search_query not in combined_text:
                    continue
            filtered.append(rec)

        if not filtered:
            no_res = ctk.CTkFrame(self.rows_container, fg_color="#1E293B", corner_radius=10)
            no_res.pack(fill="x", pady=20)
            ctk.CTkLabel(no_res, text="🔍 Aradığınız kriterlere uygun model bulunamadı.", font=ctk.CTkFont(size=13), text_color="#94A3B8").pack(pady=20)
            self._sync_scroll_bounds()
            return

        # 2. Render chunk of models (pagination prevents UI lag)
        chunk = filtered[:self.catalog_display_limit]
        for rec in chunk:
            self._build_model_row(rec)

        # 3. "Daha Fazla Göster" Button if remaining models exist
        if len(filtered) > self.catalog_display_limit:
            more_frame = ctk.CTkFrame(self.rows_container, fg_color="transparent")
            more_frame.pack(fill="x", pady=10)
            remaining = len(filtered) - self.catalog_display_limit
            btn_more = ctk.CTkButton(
                more_frame,
                text=f"⬇️ Daha Fazla Model Göster ({remaining} Model Kaldı)",
                height=34,
                fg_color="#334155",
                hover_color="#475569",
                font=ctk.CTkFont(size=11, weight="bold"),
                command=self._load_more_models,
            )
            btn_more.pack(pady=4)

        # 4. Synchronize scroll boundaries cleanly
        self._sync_scroll_bounds()

    def _build_model_row(self, rec: ModelRecommendation):
        row = ctk.CTkFrame(
            self.rows_container,
            fg_color="#1E293B",
            corner_radius=10,
            border_width=1,
            border_color="#334155",
        )
        row.pack(fill="x", pady=4)

        left_box = ctk.CTkFrame(row, fg_color="transparent")
        left_box.pack(side="left", fill="both", expand=True, padx=14, pady=8)

        title_row = ctk.CTkFrame(left_box, fg_color="transparent")
        title_row.pack(fill="x")

        score_badge = ctk.CTkLabel(
            title_row,
            text=f"%{rec.fit_score} UYUM",
            font=ctk.CTkFont(size=10, weight="bold"),
            fg_color=rec.status_color,
            text_color="#FFFFFF",
            corner_radius=6,
            width=65,
            height=20,
        )
        score_badge.pack(side="left", padx=(0, 8))

        ctk.CTkLabel(
            title_row,
            text=rec.model.name,
            font=ctk.CTkFont(size=13, weight="bold"),
            text_color="#F8FAFC",
        ).pack(side="left", padx=(0, 8))

        ctk.CTkLabel(
            title_row,
            text=f"({rec.model.author} • {rec.selected_quant.quant_name})",
            font=ctk.CTkFont(size=11),
            text_color="#94A3B8",
        ).pack(side="left")

        tr_stars = "🇹🇷 " + ("★" * rec.model.turkish_support)
        ctk.CTkLabel(
            title_row,
            text=tr_stars,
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
            wraplength=640,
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
            text=f"⚡ Hız: {rec.estimated_speed_tps}",
            font=ctk.CTkFont(size=10, weight="bold"),
            text_color="#34D399",
        ).pack(side="left", padx=(0, 10))

        ctk.CTkLabel(
            tags_row,
            text=f"💾 Bellek: ~{rec.vram_needed_gb:.1f} GB VRAM / {rec.ram_needed_gb:.1f} GB RAM",
            font=ctk.CTkFont(size=10),
            text_color="#F59E0B",
        ).pack(side="left", padx=(0, 10))

        right_box = ctk.CTkFrame(row, fg_color="transparent")
        right_box.pack(side="right", padx=14, pady=8)

        copy_btn = ctk.CTkButton(
            right_box,
            text="📋 Ollama Komutu",
            width=130,
            height=28,
            fg_color="#2563EB",
            hover_color="#1D4ED8",
            font=ctk.CTkFont(size=11, weight="bold"),
            command=lambda cmd=rec.model.ollama_run_cmd: self.copy_to_clipboard(cmd),
        )
        copy_btn.pack(side="top", pady=2)

        hf_repo = rec.model.huggingface_repo
        hf_url = f"https://huggingface.co/{hf_repo}" if "/" in hf_repo else f"https://huggingface.co/models?search={hf_repo}"
        hf_btn = ctk.CTkButton(
            right_box,
            text="🌐 HuggingFace GGUF",
            width=130,
            height=24,
            fg_color="#334155",
            hover_color="#475569",
            font=ctk.CTkFont(size=10),
            command=lambda u=hf_url: webbrowser.open(u),
        )
        hf_btn.pack(side="top", pady=2)

    def copy_to_clipboard(self, text: str):
        self.clipboard_clear()
        self.clipboard_append(text)
        self.update()
        self.status_lbl.configure(text=f"📋 Kopyalandı: '{text}' (PowerShell veya CMD'ye yapıştırabilirsiniz)")

    def show_ollama_guide(self):
        guide_win = ctk.CTkToplevel(self)
        guide_win.title("Ollama ve Yerel Model Kurulum Kılavuzu")
        guide_win.geometry("640x560")
        guide_win.minsize(580, 480)
        guide_win.transient(self)
        guide_win.grab_set()

        scroll = ctk.CTkScrollableFrame(guide_win, fg_color="#0F172A")
        scroll.pack(fill="both", expand=True, padx=16, pady=16)

        ctk.CTkLabel(
            scroll,
            text="🚀 3 Adımda Yerel Modelleri Çalıştırma",
            font=ctk.CTkFont(size=18, weight="bold"),
            text_color="#F8FAFC",
        ).pack(anchor="w", pady=(0, 12))

        steps = [
            ("1. Adım: Ollama'yı İndirin", "Ollama, Windows üzerinde yerel yapay zeka modellerini tek komutla çalıştırmanın en kolay yoludur.", "🌐 ollama.com Adresine Git", "https://ollama.com/download/windows"),
            ("2. Adım: Önerilen Komutu Kopyalayın", "LocalAI Advisor uygulamasında donanımınıza en uygun modelin yanındaki 'Ollama Komutu' butonuna basın.", None, None),
            ("3. Adım: PowerShell veya CMD'de Çalıştırın", "PowerShell veya Komut İstemi'ni (CMD) açın, kopyaladığınız komutu yapıştırıp Enter'a basın.", None, None),
        ]

        for title, desc, btn_text, btn_url in steps:
            box = ctk.CTkFrame(scroll, fg_color="#1E293B", corner_radius=10, border_width=1, border_color="#334155")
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
                d_tip = ctk.CTkFrame(scroll, fg_color="#1E293B", corner_radius=10, border_width=1, border_color="#10B981")
                d_tip.pack(fill="x", pady=6)
                ctk.CTkLabel(d_tip, text=f"💡 İpucu: Modelleri {best_d[0].mountpoint} ({best_d[0].drive_type}) Diskine Kaydetme", font=ctk.CTkFont(size=13, weight="bold"), text_color="#34D399").pack(anchor="w", padx=14, pady=(10, 4))
                ctk.CTkLabel(d_tip, text=f"Ollama varsayılan olarak C: diskine indirir. Hızlı/geniş alanınız olan {best_d[0].mountpoint} ({best_d[0].free_gb} GB Boş) diskine kaydetmek için Windows Ortam Değişkenlerine OLLAMA_MODELS = {best_d[0].mountpoint}ollama_models ekleyebilirsiniz.", font=ctk.CTkFont(size=11), text_color="#CBD5E1", wraplength=520, justify="left").pack(anchor="w", padx=14, pady=(0, 10))

    def export_report_html(self):
        if not self.specs or not self.report:
            return

        file_path = filedialog.asksaveasfilename(
            defaultextension=".html",
            filetypes=[("HTML Raporu", "*.html"), ("JSON Veri", "*.json"), ("Tüm Dosyalar", "*.*")],
            title="LocalAI Advisor Raporunu Kaydet",
            initialfile="LocalAI_Donanim_ve_Model_Raporu.html",
        )
        if not file_path:
            return

        if file_path.endswith(".json"):
            with open(file_path, "w", encoding="utf-8") as f:
                json.dump({
                    "system_specs": self.specs.to_dict(),
                    "recommendations": [r.to_dict() for r in self.report.all_recommendations],
                }, f, indent=2, ensure_ascii=False)
            messagebox.showinfo("Başarılı", f"JSON raporu başarıyla kaydedildi:\n{file_path}")
            return

        # HTML
        disks_html = "".join([
            f"<li><strong>{d.mountpoint} [{d.drive_type}] ({d.fstype}):</strong> {d.free_gb} GB Boş / {d.total_gb} GB {'(⭐ Önerilen Depolama Sürücüsü)' if d.is_best_for_models else ''} - <small>{d.drive_model}</small></li>"
            for d in self.specs.disks
        ])

        html = f"""<!DOCTYPE html>
<html lang="tr">
<head>
    <meta charset="UTF-8">
    <title>LocalAI Donanım & Model Raporu</title>
    <style>
        body {{ font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; background: #0f172a; color: #f8fafc; margin: 0; padding: 30px; }}
        .container {{ max-width: 1050px; margin: 0 auto; }}
        h1 {{ color: #38bdf8; border-bottom: 2px solid #334155; padding-bottom: 10px; }}
        .card {{ background: #1e293b; border-radius: 10px; padding: 18px; margin-bottom: 16px; border: 1px solid #334155; }}
        .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 14px; margin-bottom: 20px; }}
        .badge {{ display: inline-block; padding: 4px 10px; border-radius: 6px; font-weight: bold; font-size: 12px; }}
        table {{ width: 100%; border-collapse: collapse; margin-top: 10px; }}
        th, td {{ padding: 10px; text-align: left; border-bottom: 1px solid #334155; }}
        th {{ background: #0f172a; color: #94a3b8; }}
        code {{ background: #0f172a; padding: 3px 6px; border-radius: 4px; color: #38bdf8; font-family: Consolas, monospace; }}
    </style>
</head>
<body>
<div class="container">
    <h1>🧠 LocalAI Advisor Donanım & Model Raporu</h1>
    <h2>💻 Sistem Donanım Özeti</h2>
    <div class="grid">
        <div class="card">
            <strong>İşlemci (CPU):</strong><br>
            {self.specs.cpu.name}<br>
            <small>{self.specs.cpu.physical_cores} Çekirdek / {self.specs.cpu.logical_cores} İzlek | AVX2: {'Var' if self.specs.cpu.has_avx2 else 'Yok'}</small>
        </div>
        <div class="card">
            <strong>Ekran Kartı (GPU):</strong><br>
            {self.specs.primary_gpu.name if self.specs.primary_gpu else 'Harici GPU Yok'}<br>
            <small>VRAM: {self.specs.primary_gpu.vram_total_gb if self.specs.primary_gpu else 0} GB</small>
        </div>
        <div class="card">
            <strong>Sistem RAM:</strong><br>
            {self.specs.ram_total_gb} GB Toplam (Boş: {self.specs.ram_available_gb} GB)
        </div>
        <div class="card">
            <strong>Donanım Katmanı:</strong><br>
            <span class="badge" style="background:#2563eb;color:white;">{self.specs.hardware_tier_tr}</span>
        </div>
    </div>

    <h2>💽 Depolama Diskleri</h2>
    <div class="card">
        <ul>{disks_html}</ul>
    </div>

    <h2>⭐ Model Önerileri ({len(self.report.all_recommendations)} Model)</h2>
    <div class="card">
        <table>
            <thead>
                <tr>
                    <th>Model</th>
                    <th>Uyum</th>
                    <th>Mod</th>
                    <th>Hız</th>
                    <th>Gereken Bellek</th>
                    <th>Ollama Komutu</th>
                </tr>
            </thead>
            <tbody>
"""
        for r in self.report.all_recommendations:
            html += f"""
                <tr>
                    <td><strong>{r.model.name}</strong> ({r.model.author} • {r.selected_quant.quant_name})</td>
                    <td><span class="badge" style="background:{r.status_color};color:white;">%{r.fit_score}</span></td>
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
        messagebox.showinfo("Başarılı", f"HTML Raporu başarıyla oluşturuldu:\n{file_path}")


def launch_gui():
    app = LocalAIAdvisorApp()
    app.mainloop()


if __name__ == "__main__":
    launch_gui()
