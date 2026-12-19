# Panduan Menjalankan Qwen4-35B-A3B-Cyber di Google Colab

Panduan ini menjelaskan cara menjalankan model **Qwen4-35B-A3B-Cyber
GGUF** di Google Colab menggunakan `llama.cpp`, menyediakan API
OpenAI-compatible, membuka akses melalui Cloudflare Quick Tunnel, lalu
menghubungkannya ke Hermes Agent.

> **Catatan keamanan:** Jangan membagikan API key di chat, notebook
> publik, GitHub, atau log. Jika key pernah terekspos, buat key baru dan
> perbarui konfigurasi server serta Hermes.

------------------------------------------------------------------------

## 1. Arsitektur

Alur koneksi:

``` text
Hermes Agent (VPS)
       |
       | HTTPS + Bearer API Key
       v
Cloudflare Quick Tunnel
       |
       v
Google Colab
  cloudflared
       |
       v
llama-server :8081
       |
       v
Qwen4-35B-A3B-Cyber GGUF
       |
       v
NVIDIA GPU
```

Port `8080` tidak digunakan karena pada runtime Colab port tersebut
dapat dipakai oleh layanan Colab. Server model dijalankan pada port
`8081`.

## 2. Periksa GPU dan resource Colab

Jalankan di cell Colab:

``` bash
!nvidia-smi
!free -h
!df -h /content
```

Konfigurasi hardware yang pernah digunakan: - GPU: NVIDIA RTX PRO 6000
Blackwell - VRAM: sekitar 96 GB - RAM: sekitar 176 GiB - CUDA: 13.0

Hardware yang tersedia dapat berbeda pada sesi Colab lain.

## 3. Instal dependensi

``` bash
!apt-get update -qq
!apt-get install -y -qq git cmake build-essential ninja-build wget curl
!pip install -U huggingface_hub
```

## 4. Build llama.cpp dengan dukungan CUDA

Jika repository belum ada:

``` bash
%cd /content
!git clone https://github.com/ggml-org/llama.cpp.git
```

Masuk ke direktori dan build:

``` bash
%cd /content/llama.cpp
!cmake -B build -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release
!cmake --build build --config Release -j2 --target llama-server
```

Binary server berada di:

``` text
/content/llama.cpp/build/bin/llama-server
```

Jika folder `/content/llama.cpp` sudah ada, jangan clone ulang.
Lanjutkan dari direktori tersebut.

## 5. Download model GGUF

Repository Hugging Face:

<https://huggingface.co/sergiogmn/Qwen4-35B-A3B-Cyber-GGUF>

Download file model dan mmproj:

``` bash
!mkdir -p /content/models

!hf download sergiogmn/Qwen4-35B-A3B-Cyber-GGUF \
  Qwen4-35B-A3B-Cyber-Q4_K_M.gguf \
  mmproj-Qwen4-35B-A3B-BF16.gguf \
  --local-dir /content/models
```

File yang digunakan:

``` text
/content/models/Qwen4-35B-A3B-Cyber-Q4_K_M.gguf
/content/models/mmproj-Qwen4-35B-A3B-BF16.gguf
```

Pastikan file sudah terunduh:

``` bash
!ls -lh /content/models
```

## 6. Buat API key

Jalankan satu kali per sesi runtime:

``` python
import secrets

API_KEY = secrets.token_urlsafe(32)
print("API key berhasil dibuat. Simpan dengan aman.")
```
``` python
"--api-key", API_KEY
```
Jangan tampilkan atau membagikan API key di notebook publik. Variabel
Python akan hilang jika runtime Colab di-reset. Jika key hilang atau
runtime baru dimulai, buat key baru lalu gunakan key yang sama untuk
server dan konfigurasi Hermes.

## 7. Jalankan llama-server

Konfigurasi berikut menggunakan context slot 1.048.576 token, satu slot,
Flash Attention, dan KV cache Q8_0.

``` python
import subprocess

cmd = [
    "/content/llama.cpp/build/bin/llama-server",
    "-m", "/content/models/Qwen4-35B-A3B-Cyber-Q4_K_M.gguf",
    "--mmproj", "/content/models/mmproj-Qwen4-35B-A3B-BF16.gguf",
    "-ngl", "99",
    "-c", "1048576",
    "-np", "1",
    "-b", "512",
    "-ub", "256",
    "-ctk", "q8_0",
    "-ctv", "q8_0",
    "-fa", "on",
    "--jinja",
    "--api-key", API_KEY,
    "--host", "127.0.0.1",
    "--port", "8081"
]

log = open("/content/llama-server.log", "w")
proc = subprocess.Popen(
    cmd,
    stdout=log,
    stderr=subprocess.STDOUT
)

print("llama-server PID:", proc.pid)
```

**Penting tentang context 1M:** Log `n_ctx_slot = 1048576` menandakan
slot context dikonfigurasi sebesar itu. Hal tersebut tidak membuktikan
bahwa prompt sepanjang 1 juta token sudah diuji, atau bahwa model
memiliki kemampuan penalaran andal sepanjang 1 juta token. Pemakaian KV
cache dan kebutuhan VRAM bergantung pada panjang prompt serta beban
runtime. Anggap konfigurasi ini eksperimental sampai diuji dengan beban
nyata.

## 8. Periksa server lokal

Cek proses:

``` python
print("Server exit code:", proc.poll())
```

-   `None`: proses masih berjalan.
-   Angka selain `None`: proses sudah berhenti.

Cek log dan GPU:

``` bash
!pgrep -af llama-server
!tail -100 /content/llama-server.log
!nvidia-smi
```

Health endpoint:

``` python
import requests

r = requests.get("http://127.0.0.1:8081/health", timeout=30)
print(r.status_code, r.text)
```

Daftar model:

``` python
headers = {
    "Authorization": f"Bearer {API_KEY}",
    "Content-Type": "application/json"
}

r = requests.get(
    "http://127.0.0.1:8081/v1/models",
    headers=headers,
    timeout=30
)

print(r.status_code)
print(r.text)
```

Catat nilai `id` yang dikembalikan oleh `/v1/models`. Gunakan ID
tersebut pada permintaan chat berikutnya. Jangan menebak nama model.

## 9. Tes inference lokal

Ganti `ACTUAL_MODEL_ID_FROM_MODELS` dengan nilai `id` dari respons
`/v1/models`.

``` python
payload = {
    "model": "ACTUAL_MODEL_ID_FROM_MODELS",
    "messages": [
        {
            "role": "user",
            "content": "Reply with exactly: MODEL ONLINE"
        }
    ],
    "max_tokens": 50,
    "temperature": 0.2,
    "stream": False
}

r = requests.post(
    "http://127.0.0.1:8081/v1/chat/completions",
    headers=headers,
    json=payload,
    timeout=300
)

print(r.status_code)
print(r.text)
```

Pastikan tes lokal berhasil sebelum menyiapkan tunnel.

## 10. Instal Cloudflare Tunnel

``` bash
!wget -q https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64.deb \
  -O /content/cloudflared.deb

!apt-get install -y /content/cloudflared.deb
!cloudflared --version
```

## 11. Jalankan Cloudflare Quick Tunnel

``` python
import subprocess

log_tunnel = open("/content/cloudflared.log", "w")

tunnel = subprocess.Popen(
    [
        "cloudflared",
        "tunnel",
        "--url",
        "http://127.0.0.1:8081",
        "--no-autoupdate"
    ],
    stdout=log_tunnel,
    stderr=subprocess.STDOUT
)

print("Tunnel PID:", tunnel.pid)
```

Ambil URL publik:

``` python
import re
import time

PUBLIC_URL = None

for i in range(30):
    time.sleep(2)

    with open("/content/cloudflared.log") as f:
        logs = f.read()

    urls = re.findall(
        r"https://[a-zA-Z0-9-]+\.trycloudflare\.com",
        logs
    )

    if urls:
        PUBLIC_URL = urls[-1]
        break

if PUBLIC_URL:
    print("PUBLIC URL:", PUBLIC_URL)
    print("BASE URL:", PUBLIC_URL + "/v1")
else:
    print("Tunnel belum mendapatkan URL.")
    print(logs[-3000:])
```

Simpan URL yang muncul. Quick Tunnel menghasilkan URL sementara yang
dapat berubah ketika tunnel atau runtime dimulai ulang.

## 12. Tes endpoint melalui URL publik
Cek context 1M

``` python
!grep -E "n_slots|n_ctx_slot|load_tensors" /content/llama-server.log | tail -20
```

Tes health:

``` python
r = requests.get(PUBLIC_URL + "/health", timeout=30)
print(r.status_code, r.text)
```

Tes daftar model:

``` python
r = requests.get(
    PUBLIC_URL + "/v1/models",
    headers=headers,
    timeout=30
)

print(r.status_code)
print(r.text)
```

Tes chat publik:

``` python
payload = {
    "model": "ACTUAL_MODEL_ID_FROM_MODELS",
    "messages": [
        {
            "role": "user",
            "content": "Reply with exactly: PUBLIC API ONLINE"
        }
    ],
    "max_tokens": 50,
    "temperature": 0.2,
    "stream": False
}

r = requests.post(
    PUBLIC_URL + "/v1/chat/completions",
    headers=headers,
    json=payload,
    timeout=300
)

print(r.status_code)
print(r.text)
```

Pastikan tes publik berhasil sebelum menghubungkan Hermes.

## 13. Konfigurasi Hermes Agent

Tambahkan provider OpenAI-compatible / custom OpenAI provider di Hermes.

Isi konfigurasi:

  Pengaturan   Nilai
  ------------ -------------------------------------------------
  Provider     OpenAI-compatible / Custom OpenAI
  Base URL     `https://URL-QUICK-TUNNEL.trycloudflare.com/v1`
  API Key      API key dari variabel `API_KEY`
  Model        ID persis dari endpoint `/v1/models`

Contoh format Base URL:

``` text
https://nama-tunnel.trycloudflare.com/v1
```

Jangan menambahkan `/chat/completions` ke Base URL. Client
OpenAI-compatible akan menambahkan endpoint tersebut sendiri.

Jika Quick Tunnel dibuat ulang, perbarui Base URL di Hermes menggunakan
URL baru.

## 14. Monitoring

Pantau GPU:

``` bash
!nvidia-smi -l 1
```

Pantau log server:

``` bash
!tail -f /content/llama-server.log
```

Periksa proses:

``` bash
!pgrep -af llama-server
!pgrep -af cloudflared
```

GPU 0% saat tidak ada permintaan tidak otomatis berarti server mati.
Periksa proses, penggunaan VRAM, health endpoint, dan log sebelum
menyimpulkan server berhenti.

## 15. Troubleshooting

### `Connection refused` pada `127.0.0.1:8081`

Kemungkinan: - `llama-server` tidak berjalan. - Server crash. - Port
atau alamat host tidak sesuai.

Pemeriksaan:

``` bash
!pgrep -af llama-server
!tail -100 /content/llama-server.log
!nvidia-smi
```

### HTTP 401 Unauthorized

API key pada request tidak sama dengan API key yang digunakan saat
menjalankan `llama-server`.

Pastikan: - Variabel `API_KEY` masih tersedia. - Server diluncurkan
dengan key yang sama. - Header Authorization memakai format `Bearer`.

### Model ID tidak cocok

Ambil ID model dari:

``` text
GET /v1/models
```

Gunakan nilai `id` yang benar-benar dikembalikan server.

### Tunnel tidak bisa diakses

Periksa:

``` bash
!pgrep -af cloudflared
!tail -100 /content/cloudflared.log
```

Lalu pastikan health endpoint lokal masih berhasil:

``` python
requests.get("http://127.0.0.1:8081/health", timeout=30)
```

### Hermes tersambung tetapi model tidak menjawab

Urutan pemeriksaan: 1. Tes `http://127.0.0.1:8081/health`. 2. Tes
`/v1/models` secara lokal. 3. Tes chat completion secara lokal. 4. Tes
`/v1/models` melalui URL publik. 5. Tes chat completion melalui URL
publik. 6. Periksa Base URL, API key, dan model ID di Hermes. 7. Periksa
`/content/llama-server.log`.

Cari pesan seperti `launch_slot`, `processing task`, `prompt eval`,
`eval time`, `request exceeds context`, atau `cancel task`.

### Server berhenti

Periksa status proses:

``` python
print(proc.poll())
```

Periksa log terakhir:

``` bash
!tail -150 /content/llama-server.log
```

Pesan `cleaning up before exit` dapat menunjukkan proses sedang berhenti
secara teratur; jangan langsung menyimpulkan CUDA out-of-memory tanpa
bukti log yang sesuai.

## 16. Catatan operasional

-   Runtime Colab dapat terputus atau di-reset. File, proses, variabel,
    dan URL tunnel bisa hilang atau berubah.
-   Setelah runtime reset, periksa kembali file model, jalankan server,
    buat atau pulihkan API key dengan aman, lalu buat tunnel baru.
-   Quick Tunnel cocok untuk pengujian, bukan endpoint permanen 24/7.
-   Mulai pengujian Hermes dengan satu agent/request terlebih dahulu.
    Naikkan concurrency secara bertahap setelah stabil.
-   Jangan menganggap konfigurasi context 1M sebagai bukti bahwa seluruh
    panjang konteks sudah teruji.
-   Jangan membagikan API key atau URL endpoint privat secara terbuka.

## 17. Checklist akhir

-   [ ] GPU Colab terdeteksi.
-   [ ] `llama.cpp` berhasil dibuild dengan CUDA.
-   [ ] File model dan mmproj tersedia.
-   [ ] API key dibuat dan disimpan dengan aman.
-   [ ] `llama-server` berjalan pada port `8081`.
-   [ ] `/health` lokal berhasil.
-   [ ] `/v1/models` lokal berhasil dan model ID dicatat.
-   [ ] Chat completion lokal berhasil.
-   [ ] Cloudflare Quick Tunnel berjalan.
-   [ ] `/health` publik berhasil.
-   [ ] `/v1/models` publik berhasil.
-   [ ] Chat completion publik berhasil.
-   [ ] Hermes memakai Base URL, API key, dan model ID yang benar.

------------------------------------------------------------------------

**Endpoint API yang digunakan:**

``` text
Base URL: https://URL-QUICK-TUNNEL.trycloudflare.com/v1
Models:   GET  /v1/models
Health:   GET  /health
Chat:     POST /v1/chat/completions
```
