# 🤝 Contributing to LocalAI Advisor

Thank you for your interest in contributing to **LocalAI Advisor**! 🎉  
We welcome contributions from developers, AI enthusiasts, and hardware specialists worldwide.

---

## 📌 Important Notice on Pull Requests

> [!IMPORTANT]
> **Manual Review Policy**: All Pull Requests submitted to LocalAI Advisor are **manually reviewed and tested** by the project maintainer before merging. There is no automated auto-merge mechanism. Please ensure your PR includes a clear explanation of changes and how they were tested.

---

## 🚀 How to Contribute

### 1. Fork & Clone
1. Fork the repository on GitHub: [https://github.com/keplerTR/LocalAI-Advisor](https://github.com/keplerTR/LocalAI-Advisor).
2. Clone your fork locally:
   ```bash
   git clone https://github.com/<your-username>/LocalAI-Advisor.git
   cd LocalAI-Advisor
   ```

### 2. Set Up Development Environment
1. Create and activate a Python 3.10+ virtual environment:
   ```powershell
   python -m venv .venv
   .venv\Scripts\activate
   ```
2. Install dependencies:
   ```powershell
   pip install -r requirements.txt
   ```

### 3. Create a Feature Branch
Always create a descriptive branch for your work:
```bash
git checkout -b feature/your-feature-name
# or for bug fixes:
git checkout -b fix/your-bug-fix
```

### 4. Code & Test
- Run the application from source:
  ```powershell
  python src/main.py
  ```
- If modifying hardware scanning or model evaluation logic, test the standalone modules:
  ```powershell
  python src/hardware_scanner.py
  python src/online_model_sync.py
  ```
- If creating binary packaging changes, test the PyInstaller compilation:
  ```powershell
  python build_exe.py
  ```

### 5. Commit with Conventional Commits
We follow the **[Conventional Commits](https://www.conventionalcommits.org/)** specification for meaningful and readable git history:

- `feat:` A new feature (e.g., `feat(hardware): add NPU detection for Intel Core Ultra`)
- `fix:` A bug fix (e.g., `fix(gui): resolve clipping issue on multi-monitor setups`)
- `docs:` Documentation changes (e.g., `docs: update installation instructions in README`)
- `perf:` Performance improvements (e.g., `perf(scanner): optimize WMI query latency`)
- `refactor:` Code refactoring without behavioral changes
- `test:` Adding or updating tests
- `chore:` Maintenance tasks, dependency bumps, or build updates

Example:
```bash
git commit -m "feat(models): add support for DeepSeek-V3 architecture"
```

### 6. Push & Submit a Pull Request
1. Push your branch to your GitHub fork:
   ```bash
   git push origin feature/your-feature-name
   ```
2. Open a Pull Request on GitHub against the `main` branch of `keplerTR/LocalAI-Advisor`.
3. Fill out the provided Pull Request template detailing what was changed and how it was tested.

---

## 🎨 Coding Guidelines & Architecture Rules

1. **In-Process Performance**:
   - Hardware detection must run **in-process** via native Windows APIs (`ctypes`, `winreg`, `win32com`, NVML) whenever possible. Avoid spawning heavy CLI subprocesses (like `cpuinfo` or external scripts) that degrade startup time or create fork issues in PyInstaller.

2. **Non-Blocking UI Thread**:
   - Never execute blocking network requests (e.g., Hugging Face API queries) or heavy WMI calls directly on the CustomTkinter main thread. Always dispatch heavy tasks to background daemon threads and update the UI via `self.after()`.

3. **Defensive Model Parsing**:
   - When parsing metadata from online APIs or community model cards, always wrap property extraction in safe `try/except` blocks and provide sensible fallbacks. An unexpected model naming convention must never crash the advisor.

4. **Python Standards**:
   - Follow **PEP 8** style guidelines.
   - Use descriptive variable names and type hints where appropriate.

---

## 💬 Questions & Community

Have questions or want to discuss local AI model performance?  
Head over to **[GitHub Discussions](https://github.com/keplerTR/LocalAI-Advisor/discussions)** to share hardware benchmarks, ask questions, or connect with the community!
