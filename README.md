# 🧠 LocalAI Advisor

[![Platform: Windows](https://img.shields.io/badge/Platform-Windows%2010%20%2F%2011-0078D6?style=flat&logo=windows)](https://microsoft.com)
[![Python: 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat&logo=python)](https://python.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-10B981?style=flat)](LICENSE)
[![Release: v2.0.0](https://img.shields.io/badge/Release-v2.0.0-8B5CF6?style=flat)]()

> **Instant hardware diagnostics and live AI model recommendation engine for Windows.**  
> Automatically detects your CPU instructions (AVX2/AVX-512), multi-GPU VRAM aggregation, GPU memory bandwidth, System RAM clock & channels (DDR4/DDR5), and NVMe/SSD storage volumes to recommend the fastest local LLMs with physics-grounded throughput estimation (inspired by `llmfit`) and 1-click Ollama commands.

![LocalAI Advisor Screenshot](<img width="1262" height="1040" alt="github" src="https://github.com/user-attachments/assets/2ca556ce-daaf-4cd7-b5a3-6eec1e9f0ada" />)

---

## ✨ Key Features

- **⚡ Zero-Overhead Hardware Diagnostic**:
  - Native in-process CPU instruction inspection (`AVX`, `AVX2`, `AVX-512`, `NEON`) and multi-socket detection.
  - Multi-GPU VRAM aggregation and GPU memory bandwidth lookup table (~40 GPU models) with 32-bit overflow correction.
  - RAM clock speed (MHz), memory type (DDR4/DDR5), and channel configuration detection for accurate memory bandwidth calculation.
  - Multi-threaded non-blocking scanning that never freezes the user interface.

- **💽 Smart Multi-Disk NVMe/SSD Storage Engine**:
  - Automatically queries Windows Storage WMI (`MSFT_PhysicalDisk` & `MSFT_Partition`) to identify physical drive media types (**NVMe SSD**, **SATA SSD**, **HDD**).
  - Smartly prioritizes high-speed NVMe drives over mechanical HDDs to ensure 30x faster model load times into RAM/VRAM.

- **🌐 Live Hugging Face & Auto-Sync Engine**:
  - Automatic background sync from Hugging Face on startup (with 30-minute stale cache check).
  - Dynamic extraction of release years (e.g. `(2025)`), Mixture of Experts (MoE) active parameter scaling, and uncensored/abliterated tags.
  - Real hardware compatibility verification cross-checked against your system's VRAM + RAM capacity.
  - Live "Last synced from Hugging Face: X min ago" status indicator.

- **🎯 Physics-Grounded Speed & Compatibility Engine (llmfit approach)**:
  - Bandwidth-based token generation speed calculation: `Throughput = (Bandwidth × Efficiency) / (Active Model Footprint + KV Cache)`.
  - Amdahl's Law layer-split latency modeling for hybrid GPU+RAM offload.
  - MoE architecture support distinguishing between total memory requirement and sparse active expert decode speed.
  - Fully dynamic, hardware-scaled featured recommendations (large models for high VRAM, lightweight models for entry systems).

- **🔍 Advanced Catalog Filtering**:
  - Filter models by uncensored / abliterated status.
  - Filter models by release date (All Time, Last 1 Month, Last 6 Months, Last 1 Year).
  - Instant debounced search and category tabs with smooth chunked pagination.

- **📋 1-Click Deployment & Built-in Ollama Guide**:
  - Copy ready-to-run `ollama run <model>` CLI commands directly to your clipboard.
  - Built-in beginner-friendly 3-step guide for local model setup and multi-drive storage path configuration (`OLLAMA_MODELS`).

- **📦 Standalone Portable Executable**:
  - Single standalone `.exe` compiled with PyInstaller—no Python installation or environment setup required for end users.
  - In-app automatic update notification via GitHub Releases API.

---

## 🖥️ Hardware Capability Tiers

| Tier | Name | Target Hardware | Recommended Model Classes |
| :--- | :--- | :--- | :--- |
| **Tier 5** | 🌟 Monster AI Workstation | **24 GB+ VRAM** (RTX 3090/4090, Multi-GPU) | `32B`, `70B` at maximum quantization |
| **Tier 4** | 🚀 High-End AI Setup | **12 - 16 GB VRAM** (RTX 4070/4080, RX 7800) | `14B`, `8B (Q8_0)` at 60-100+ tok/s |
| **Tier 3** | ⚡ Balanced AI (Sweet Spot) | **8 GB VRAM** (RTX 3060/3070/4060) | `7B` - `9B` at `Q4_K_M` / `Q5_K_M` |
| **Tier 2** | ⚙️ Entry-to-Mid AI | **4 - 6 GB GPU** / **16 GB RAM** | `1B` - `3B` (VRAM), `7B` (Hybrid Offload) |
| **Tier 1** | 💻 Basic CPU Only | **Integrated Graphics** / **8-16 GB RAM** | `1B` - `3.2B` on CPU AVX2 instructions |

---

## 🚀 Getting Started

### Option 1: Standalone Portable Application (Recommended)

1. Download `LocalAI-Advisor.exe` from the latest GitHub Releases.
2. Launch the application. Hardware scanning begins automatically in under a second.
3. Pick your desired model and click **📋 Ollama Command** to copy the run command.

### Option 2: Running from Source

```bash
# 1. Clone repository
git clone https://github.com/keplerTR/LocalAI-Advisor.git
cd LocalAI-Advisor

# 2. Create virtual environment
python -m venv .venv
.venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Launch application
python src/main.py
```

---

## 🛠️ Building the Standalone `.EXE`

To compile the single-file portable Windows executable yourself:

```bash
python build_exe.py
```

The compiled binary will be placed in `dist/LocalAI-Advisor.exe`.

---

## 📂 Project Architecture

```
LocalAI-Advisor/
├── assets/
│   ├── app_icon.ico        # Multi-resolution Windows icon (16x16 to 256x256)
│   └── logo.png            # AI neural chip application logo
├── src/
│   ├── main.py             # Entry point with multiprocessing freeze_support
│   ├── hardware_scanner.py # CPU/GPU/RAM/Disk hardware diagnostic engine
│   ├── model_database.py   # Curated LLM metadata & quantization memory matrix
│   ├── recommender_engine.py # Compatibility scoring & token speed estimation
│   ├── online_model_sync.py # Dynamic Hugging Face API sync & JSON cache
│   └── gui_app.py          # CustomTkinter dark-mode desktop interface
├── .github/
│   ├── ISSUE_TEMPLATE/
│   │   ├── bug_report.md       # Standardized bug reporting template
│   │   └── feature_request.md  # Feature suggestion template
│   └── PULL_REQUEST_TEMPLATE.md # PR guidelines and checklist
├── build_exe.py            # PyInstaller one-click build automation script
├── generate_logo.py        # PIL procedural icon generator
├── requirements.txt        # Python package dependencies
├── CONTRIBUTING.md         # Contribution and coding guidelines
├── LICENSE                 # MIT License
└── README.md               # Project documentation
```

---

## 🔒 Verifying the Binary (SHA256)

Every official release includes the SHA256 hash of the compiled `.exe` binary. To verify that the file you downloaded has not been tampered with:

**Windows (PowerShell):**
```powershell
Get-FileHash .\LocalAI-Advisor.exe -Algorithm SHA256 | Format-List
```

**Windows (Command Prompt):**
```cmd
certutil -hashfile LocalAI-Advisor.exe SHA256
```

Compare the output hash with the one listed on the [GitHub Releases](https://github.com/keplerTR/LocalAI-Advisor/releases) page. They must match exactly.

---

## 🛡️ Security & Antivirus Notice

LocalAI Advisor is compiled into a standalone Windows executable using **PyInstaller**. Some antivirus engines — particularly smaller, less-established ones — may occasionally flag PyInstaller-packaged applications as a false positive. This is a [well-known industry-wide issue](https://github.com/pyinstaller/pyinstaller/issues/6754) that affects many legitimate open-source Python applications.

**Key facts:**
- ✅ Major antivirus engines (**Microsoft Defender**, **Kaspersky**, **Bitdefender**, **ESET**, **Malwarebytes**) do **not** flag LocalAI Advisor.
- ✅ The entire source code is **100% open** and available for audit in this repository.
- ✅ You can always **build from source** yourself using `python build_exe.py` to produce your own trusted binary.
- ✅ SHA256 hashes are published with every release for binary integrity verification.

If your antivirus flags the `.exe`, you can safely add an exception or [run from source](#option-2-running-from-source) instead.

---

## 🤝 Contributing

Contributions, bug reports, and feature suggestions are always welcome!  
Please read our **[Contributing Guidelines (CONTRIBUTING.md)](CONTRIBUTING.md)** for detailed instructions on development setup, coding standards, and how to submit a Pull Request.

> [!NOTE]
> All Pull Requests are manually reviewed and tested by the maintainer before merging.

---

## 💬 Feedback & Discussions

Have questions, model benchmark results, or hardware compatibility tips to share?  
Join our community on **[GitHub Discussions](https://github.com/keplerTR/LocalAI-Advisor/discussions)**!

---

## 📜 License

Distributed under the MIT License. See [`LICENSE`](LICENSE) for more information.
