# 🧠 LocalAI Advisor

[![Platform: Windows](https://img.shields.io/badge/Platform-Windows%2010%20%2F%2011-0078D6?style=flat&logo=windows)](https://microsoft.com)
[![Python: 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat&logo=python)](https://python.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-10B981?style=flat)](LICENSE)
[![Release: v1.3.0](https://img.shields.io/badge/Release-v1.3.0-8B5CF6?style=flat)]()

> **Instant hardware diagnostics and live AI model recommendation engine for Windows.**  
> Automatically detects your CPU instructions (AVX2/AVX-512), GPU VRAM (NVIDIA NVML / AMD / Intel), System RAM, and NVMe/SSD storage volumes to recommend the fastest local LLMs you can run with 1-click Ollama commands.

![LocalAI Advisor Screenshot](<img width="1262" height="1040" alt="github" src="https://github.com/user-attachments/assets/2ca556ce-daaf-4cd7-b5a3-6eec1e9f0ada" />
)

---

## ✨ Key Features

- **⚡ Zero-Overhead Hardware Diagnostic**:
  - Native in-process CPU instruction inspection (`AVX`, `AVX2`, `AVX-512`, `NEON`) with zero subprocess fork overhead.
  - Accurate dedicated GPU VRAM detection with unsigned 32-bit overflow correction for modern 8GB+ graphics cards.
  - Multi-threaded non-blocking scanning that never freezes the user interface.

- **💽 Smart Multi-Disk NVMe/SSD Storage Engine**:
  - Automatically queries Windows Storage WMI (`MSFT_PhysicalDisk` & `MSFT_Partition`) to identify physical drive media types (**NVMe SSD**, **SATA SSD**, **HDD**).
  - Smartly prioritizes high-speed NVMe drives over mechanical HDDs to ensure 30x faster model load times into RAM/VRAM.

- **🌐 Live Hugging Face & Ollama Sync**:
  - Dynamically queries Hugging Face APIs for trending GGUF & text-generation models.
  - Robust parser supporting Mixture of Experts (MoE), decimal parameter sizes (`0.5B`, `1.5B`, `3.8B`, `70.6B`), and custom quantizations with offline cache fallback.

- **🎯 Intelligent Compatibility & Speed Engine**:
  - Evaluates memory footprints across `Q4_K_M`, `Q5_K_M`, and `Q8_0` quantizations.
  - Predicts realistic token generation speeds (tok/s) across **100% GPU VRAM**, **Hybrid (GPU + RAM)**, and **Pure CPU / AVX2** execution modes.
  - Curates top recommendations for **⚡ Ultra Fast**, **⚖️ Sweet Spot**, **🧠 Deep Reasoning (R1 / CoT)**, and **💻 Coding & Dev**.

- **📋 1-Click Deployment & Setup Guide**:
  - Copy ready-to-run `ollama run <model>` CLI commands directly to your clipboard.
  - Built-in beginner-friendly 3-step guide for local model setup and multi-drive storage path configuration (`OLLAMA_MODELS`).

- **📦 Standalone Portable Executable**:
  - Single standalone `.exe` compiled with PyInstaller—no Python installation or environment setup required for end users.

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
