<div align="center">

# Penghitung Motor

**Deteksi, lacak, dan hitung motor yang masuk dan keluar secara real-time dengan YOLOv5 dan ByteTrack, langsung dari browser.**

![Python](https://img.shields.io/badge/Python-3.10--3.12-3776AB?logo=python&logoColor=white)
![YOLOv5](https://img.shields.io/badge/YOLOv5-Ultralytics-0B23A9)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?logo=opencv&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-3BABC3?logo=flask&logoColor=white)
![SQLite](https://img.shields.io/badge/SQLite-003B57?logo=sqlite&logoColor=white)

[Instalasi](#instalasi) · [Menjalankan](#menjalankan) · [Cara menggunakan](#cara-menggunakan) · [Struktur file](#struktur-file) · [Kendala umum](#kendala-umum)

<img src="docs/tampilan.png" alt="Tampilan aplikasi Penghitung Motor" width="900">

</div>

## Fitur

- **Tiga jenis sumber**: webcam, file video, atau alamat RTSP/HTTP dari kamera CCTV.
- **Garis hitung bisa digeser** langsung di atas video, dengan arah masuk dan keluar yang bisa ditukar.
- **Pelacakan per motor**: setiap motor punya ID, dan ada zona mati di sekitar garis supaya kotak yang bergetar tidak terhitung berulang.
- **Dasbor langsung**: jumlah masuk, keluar, yang masih di dalam, grafik per waktu, dan foto setiap lintasan.
- **Data tersimpan** di SQLite dan bisa diunduh sebagai CSV.
- **Menyambung ulang otomatis** saat stream kamera terputus.

## Cara kerja

```mermaid
flowchart LR
    A[Kamera, video, atau RTSP] --> B[YOLOv5<br>deteksi motor]
    B --> C[ByteTrack<br>beri ID]
    C --> D{Melewati<br>garis?}
    D -- ya --> E[(SQLite)]
    D -- tidak --> F[Tampilan browser]
    E --> F
    E --> G[Ekspor CSV]
```

## Kebutuhan

| Komponen | Keterangan |
| --- | --- |
| Python | 3.10 sampai 3.12 (diuji di 3.12, Windows 11) |
| Internet | Diperlukan saat instalasi dan saat model pertama kali dimuat, karena kode YOLOv5 diunduh dari GitHub |
| GPU NVIDIA | Opsional, tetapi jauh lebih lancar daripada CPU |

## Instalasi

**1. Clone repo**

```bash
git clone https://github.com/RifqiArchery/detect-and-count-motorcycles.git
cd detect-and-count-motorcycles
```

**2. Buat dan aktifkan virtual environment**

Windows (PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

Linux atau macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

**3. Pasang dependensi**

```bash
pip install -r requirements.txt
```

Untuk memakai GPU NVIDIA di Windows, pasang dulu `torch` dan `torchvision` versi CUDA dengan perintah dari [pytorch.org](https://pytorch.org/get-started/locally/), baru jalankan perintah di atas.

**4. Unduh model motor**

```bash
curl -L -o yolov5s.pt https://github.com/ultralytics/yolov5/releases/download/v7.0/yolov5s.pt
```

Di PowerShell, tulis `curl.exe` sebagai pengganti `curl`. Simpan filenya di folder yang sama dengan `app.py`.

> [!IMPORTANT]
> `motor.pt` yang disertakan di repo ini mengenali kelas `Helmet` dan `No Helmet`, bukan motor. Yang terhitung adalah kepala pengendara, jadi motor yang berboncengan terhitung lebih dari satu. Untuk menghitung motor, pakai `yolov5s.pt`.

### Pilihan model

| Model | Yang dihitung | Sumber |
| --- | --- | --- |
| `yolov5s.pt` | Motor. Ringan, disarankan | Unduh lewat langkah 4 |
| `yolov5x.pt` | Motor. Model terbesar, butuh GPU | [Rilis YOLOv5](https://github.com/ultralytics/yolov5/releases/tag/v7.0) |
| `motor.pt` | Kepala pengendara, dengan atau tanpa helm | Sudah ada di repo |

Semua file `.pt` di folder proyek, atau satu folder di atasnya, otomatis muncul di pilihan model.

## Menjalankan

```bash
python app.py
```

Browser terbuka otomatis di <http://127.0.0.1:5000>. Tekan `Ctrl+C` di terminal untuk berhenti.

Di Windows, `jalankan.bat` juga bisa diklik dua kali. File ini memakai Python bawaan sistem, jadi dependensinya harus terpasang di sana, bukan hanya di `.venv`.

| Opsi | Fungsi | Contoh |
| --- | --- | --- |
| `--port` | Mengganti port, bawaan `5000` | `python app.py --port 8080` |
| `--no-browser` | Tidak membuka browser otomatis | `python app.py --no-browser` |

## Cara menggunakan

1. **Pilih sumber.**

   | Sumber | Isian |
   | --- | --- |
   | Kamera | Nomor kamera. `0` untuk webcam utama, `1` untuk kamera berikutnya |
   | File video | File `mp4`, `avi`, `mkv`, `mov`, `webm`, atau `m4v` |
   | Alamat | URL stream, misalnya `rtsp://192.168.1.10/stream1`, atau path file di komputer |

2. **Pilih model** `yolov5s.pt`, lalu tekan **Mulai**.
3. **Atur garis hitung.** Tarik kedua ujung garis sampai memotong jalur motor. Panah biru menunjukkan arah masuk.
4. **Tukar arah** kalau masuk dan keluar terbalik.
5. **Atur keyakinan minimum.** Naikkan kalau banyak salah deteksi, turunkan kalau ada motor yang terlewat.
6. **Unduh CSV** untuk mengambil data sesi ini, atau **Mulai dari 0** untuk membuka sesi baru.

### Isi file CSV

Pemisahnya titik koma.

| Kolom | Isi |
| --- | --- |
| `waktu` | Tanggal dan jam motor melewati garis |
| `arah` | `masuk` atau `keluar` |
| `id_objek` | ID pelacakan |
| `kelas` | Kelas hasil deteksi, misalnya `motorcycle` |
| `keyakinan` | Nilai keyakinan, 0 sampai 1 |

## Struktur file

```text
detect-and-count-motorcycles/
├── app.py               # server Flask: halaman, API, stream video, ekspor CSV
├── counter.py           # deteksi, pelacakan, penghitungan garis, penyimpanan
├── templates/
│   └── index.html       # tampilan dasbor
├── docs/
│   └── tampilan.png     # gambar untuk README
├── motor.pt             # model helm (Helmet / No Helmet)
├── requirements.txt     # daftar dependensi
├── jalankan.bat         # pintasan untuk Windows
├── data/                # dibuat otomatis, tidak ikut ke Git
│   ├── config.json      # posisi garis, arah, keyakinan, model terakhir
│   └── hitungan.db      # riwayat hitungan dan foto lintasan
└── videos/              # dibuat saat mengunggah video, tidak ikut ke Git
```

Bagian utama `counter.py`:

| Kelas | Tugas |
| --- | --- |
| `Engine` | Memuat model dan menjalankan proses deteksi sampai tampilan |
| `LineCounter` | Menentukan kapan dan ke arah mana motor melewati garis |
| `LiveCapture` | Mengambil frame terbaru dari kamera dan menyambung ulang |
| `Store` | Menyimpan dan merangkum data di SQLite |

## Kendala umum

| Masalah | Solusi |
| --- | --- |
| Sumber video tidak bisa dibuka | Coba nomor kamera lain, tutup aplikasi lain yang memakai kamera, atau periksa alamat RTSP |
| Muncul peringatan bahwa model bukan mengenali motor | Ganti model ke `yolov5s.pt` |
| FPS rendah | Pakai `yolov5s.pt` dan pasang PyTorch versi CUDA |
| Motor lewat tetapi tidak terhitung | Pastikan garis memotong jalur motor, lalu turunkan keyakinan minimum |
| Port 5000 sudah dipakai | Jalankan `python app.py --port 8080` |
| Gagal memuat model pertama kali | Periksa koneksi internet, karena kode YOLOv5 diunduh dari GitHub |

## Kredit

[Ultralytics YOLOv5](https://github.com/ultralytics/yolov5) · [ByteTrack](https://github.com/ifzhang/ByteTrack) · [Flask](https://flask.palletsprojects.com/) · [OpenCV](https://opencv.org/)
