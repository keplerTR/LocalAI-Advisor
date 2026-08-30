# 🧠 LocalAI Advisor (Windows Yerel Yapay Zeka & Donanım Danışmanı)

**LocalAI Advisor**, Windows işletim sisteminde çalışan, kurulduğu/açıldığı anda bilgisayarınızın tüm donanım özelliklerini (CPU, GPU, VRAM, RAM, AVX2 komut setleri, disk alanı) derinlemesine tarayan ve donanımınıza göre **en yüksek performansla çalışacak yerel yapay zeka (LLM) modellerini** öneren modern bir masaüstü uygulamasıdır.

---

## ✨ Temel Özellikler

### 1. 🔍 Otomatik ve Derinlemesine Donanım Taraması
- **İşlemci (CPU)**: Model, çekirdek/izlek sayısı, saat hızı ve LLM çıkarımı için kritik olan **AVX, AVX2, AVX-512** komut setlerinin desteği.
- **Ekran Kartı (GPU)**: 
  - **NVIDIA**: Model, tam VRAM boyutu, CUDA & Tensor Core desteği, sürücü sürümü (NVML doğrudan donanım kütüphanesi ile).
  - **AMD Radeon & Intel Arc / Iris Xe**: Model, VRAM ve DirectML/Vulkan uyumluluğu.
- **Sistem RAM**: Toplam bellek, boş/kullanılabilir bellek ve kullanım yüzdesi.
- **Depolama**: Model dosyalarının indirilmesi için C:\ sürücüsündeki kullanılabilir boş alan.
- **Donanım Katmanı (Tier)**: Sistemin yapay zeka gücünü özetleyen akıllı katman puanı (örn. *Canavar AI İstasyonu*, *Üst Düzey 12GB VRAM*, *Dengeli 8GB VRAM*, *Giriş Seviyesi Hibrit*, *Temel Saf CPU*).

### 2. 🎯 Akıllı Model ve Kuantizasyon Öneri Motoru
- En güncel açık ağırlıklı modeller (Llama 3.2, Llama 3.1, Qwen 2.5, DeepSeek-R1 Distill, Phi-4, Gemma 2 vb.) donanımınızın bellek sınırlarıyla eşleştirilir.
- **4 Temel Öne Çıkan Kategori**:
  - ⚡ **Işık Hızı (Ultra Fast)**: Donanımı hiç zorlamadan anlık yanıt veren model (örn. Llama 3.2 1B/3B, 50-100+ tok/sn).
  - ⚖️ **En İyi Denge (Önerilen Sweet Spot)**: Donanım sınırlarını en verimli kullanan standart model (örn. Llama 3.1 8B, Qwen 2.5 7B).
  - 🧠 **Derin Mantık & Düşünce (Reasoning)**: Düşünce zinciri (CoT) üreten zeka şampiyonları (örn. DeepSeek R1 Distill Qwen 7B/14B, Phi-4).
  - 💻 **Yazılım & Kodlama (Coder)**: Yazılımcılar için optimize edilmiş modeller (örn. Qwen 2.5 Coder 7B/14B).
- **Detaylı Metrikler**:
  - Çalışma Modu: `%100 GPU VRAM`, `Hibrit GPU+RAM`, `Saf CPU/AVX2`.
  - Tahmini Üretim Hızı (Token/Saniye).
  - Önerilen Kuantizasyon (`Q4_K_M`, `Q5_K_M`, `Q8_0`).
  - Gerekli VRAM ve RAM miktarı.

### 3. 🚀 Tek Tıkla Kullanım ve Dağıtım
- **Ollama Komutu Kopyalama**: Tek tıkla `ollama run ...` komutunu panoya kopyalama.
- **Hugging Face GGUF & LM Studio**: Modellerin doğrudan GGUF indirme sayfalarına erişim.
- **Rapor Dışa Aktarma**: Sistem donanım ve öneri raporunu şık bir **HTML** veya **JSON** dosyası olarak kaydetme.
- **Tek Dosya EXE (Portable)**: Kurulum gerektirmeyen, Python kurulu olmayan bilgisayarlarda da doğrudan çalışan tek dosya `.exe`.

---

## 📂 Proje Yapısı

```
LocalAI-Advisor/
├── dist/
│   └── LocalAI-Advisor.exe      # Tek dosya çalıştırılabilir bağımsız EXE
├── src/
│   ├── hardware_scanner.py      # CPU (AVX2), GPU (NVIDIA NVML / AMD / Intel), RAM, Disk tarayıcısı
│   ├── model_database.py        # Güncel LLM modelleri ve bellek matrisi veritabanı
│   ├── recommender_engine.py    # Donanım eşleştirme ve hız hesaplama algoritması
│   ├── gui_app.py               # Modern CustomTkinter Windows 11 Dark Mode Arayüzü
│   └── main.py                  # Uygulama başlangıç noktası
├── build_exe.py                 # PyInstaller ile otomatik EXE derleme betiği
├── requirements.txt             # Python bağımlılıkları
└── README.md                    # Dokümantasyon
```

---

## 💻 Kaynak Koddan Çalıştırma

Geliştirici ortamında Python ile çalıştırmak için:

```powershell
# 1. Proje dizinine gidin
cd C:\Users\sputnik-1\.gemini\antigravity\scratch\LocalAI-Advisor

# 2. Bağımlılıkları yükleyin
pip install -r requirements.txt

# 3. Uygulamayı başlatın
python src/main.py
```

---

## 🛠️ Yeniden .EXE Derleme

Uygulamayı tek bir taşınabilir `.exe` dosyası haline getirmek için:

```powershell
python build_exe.py
```

Derleme tamamlandığında `dist\LocalAI-Advisor.exe` konumunda bağımsız dosyanız hazır olacaktır.
