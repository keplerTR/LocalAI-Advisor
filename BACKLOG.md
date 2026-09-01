# 📋 LocalAI Advisor — Future Roadmap & Backlog

This document tracks planned features and ideas for future releases of LocalAI Advisor.  
Items listed here are **not currently being worked on** — they serve as a reference for potential future development.

---

## 🌐 Web-Based Alternative (Item #16)

**Status**: 💤 Idea / Not Started  
**Priority**: Low  
**Estimated Effort**: Major (new project)

**Concept**: Create a lightweight web companion to LocalAI Advisor:
1. User downloads a small (~1 MB) standalone hardware scanner executable.
2. The scanner runs locally and produces a JSON hardware profile (CPU, GPU, RAM, storage).
3. User uploads the JSON to a web dashboard (hosted on GitHub Pages or similar).
4. The web dashboard provides the same model recommendations, comparisons, and Ollama commands — but without requiring a full desktop application.

**Benefits**:
- Lower barrier to entry for users hesitant to download `.exe` files.
- Cross-platform hardware scanning (if the scanner supports macOS/Linux).
- Shareable hardware profiles and recommendation links.

**Technical Considerations**:
- Web frontend could use React or vanilla JS with a static JSON model database.
- Hardware scanner would need to be compiled for Windows, macOS, and Linux.
- Privacy: all hardware data stays local or is only shared voluntarily.

---

## 🍎 macOS & Hackintosh Support (Item #17)

**Status**: 💤 Idea / Not Started  
**Priority**: Medium (growing demand from Apple Silicon users)  
**Estimated Effort**: Major (cross-platform refactor)

**Concept**: Extend LocalAI Advisor to support macOS, particularly Apple Silicon (M1/M2/M3/M4) systems:

**Hardware Detection**:
- Use `system_profiler SPHardwareDataType` for CPU, RAM, and chip identification.
- Apple Silicon unified memory: no separate VRAM — the entire RAM pool is shared between CPU and GPU.
- Memory bandwidth detection via chip model lookup (M1: ~68 GB/s, M2: ~100 GB/s, M3 Max: ~400 GB/s, M4 Max: ~546 GB/s, M2 Ultra: ~800 GB/s).

**Runtime Integration**:
- Support MLX (Apple's ML framework) as an alternative to Ollama/llama.cpp.
- MLX can leverage Apple's Neural Engine for additional acceleration.

**UI Considerations**:
- CustomTkinter works on macOS but may need Retina display scaling adjustments.
- Consider a native SwiftUI or Electron-based alternative for better macOS integration.

**Hackintosh Considerations**:
- Hackintosh systems may report Apple Silicon features despite running on Intel/AMD hardware.
- Need fallback detection paths for non-genuine Apple hardware.

---

## 📝 Additional Ideas (Unsorted)

- **Ollama REST API Integration**: Detect running Ollama instances (`localhost:11434`), show installed models, and trigger model downloads directly from the advisor.
- **Benchmark Mode**: Run actual inference benchmarks on the user's hardware using a small test model, providing real tok/s measurements instead of estimates.
- **Context Length Calculator**: Slider-based KV cache memory calculator showing VRAM impact of 4k → 8k → 16k → 32k → 64k → 128k context windows.
- **Community Hardware Database**: Anonymous opt-in system where users can submit their hardware specs and actual benchmark results to build a crowd-sourced performance database.
- **LM Studio Integration**: Auto-detect LM Studio installation and provide compatible GGUF download links.
- **Docker / WSL Support**: Detect Docker and WSL2 environments for GPU passthrough configurations.
