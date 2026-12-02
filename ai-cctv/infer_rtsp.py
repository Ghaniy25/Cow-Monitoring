# pip install ultralytics opencv-python requests
import os
import re
import sys
import time
import json
import socket
import tempfile
import subprocess
import threading
from collections import deque
from urllib.parse import urlparse
import requests
from pathlib import Path

# Optimasi FFMPEG RTSP: paksa TCP + nonaktifkan buffer internal agar 0 delay
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp|fflags;nobuffer|flags;low_delay"
os.environ.setdefault("YOLO_CONFIG_DIR", tempfile.gettempdir())

import cv2
import numpy as np
import torch
from ultralytics import YOLO

_SCRIPT_FILE = Path(__file__).resolve()

# Sumber RTSP dari STB yang masuk ke Tailscale Laptop (MediaMTX lokal port 8554)
SOURCE = os.getenv("BOVISION_RTSP_SOURCE", "rtsp://localhost:8554/kandang-raw")
WEIGHTS = "exp-4.pt"     # Tinggal ubah angkanya (misal "exp-4.pt") lalu Ctrl+S untuk ganti model otomatis!
CONF = 0.40              # Confidence SIANG hari (ketat agar siang hari tidak halu)
CONF_NIGHT = 0.28        # Confidence MALAM hari / IR (agar sapi gelap terdeteksi tapi tembok 0.24 terbuang)
IOU_NMS = 0.42           # NMS IoU lebih rapat (mencegah 1 sapi punya 2 kotak seperti #4 & #16)
IMGSZ = 640              # Resolusi inferensi (640 menangkap sapi jauh di kanan atas jauh lebih baik dari 480)
MIN_HITS = 1             # Langsung tampilkan begitu lolos filter tanpa jeda tunggu
VOTE_WINDOW = 7          # Stabilizer perilaku: majority voting dari N frame terakhir per sapi

_default_show = "true" if (os.name == "nt" or os.getenv("DISPLAY")) else "false"
SHOW = os.getenv("BOVISION_SHOW", _default_show).strip().lower() in ("1", "true", "yes", "on")
TARGET_STREAM_FPS = int(os.getenv("BOVISION_STREAM_FPS", "25"))   # FPS video live ke website VPS & window OpenCV
JPEG_QUALITY = int(os.getenv("BOVISION_JPEG_QUALITY", "70"))      # Kualitas JPEG optimal (cepat & hemat bandwidth ke VPS)

# Alamat Backend Web Dashboard BOVISION di VPS Teman (Otomatis deteksi port 80 / 8000 / 8080)
BACKEND_URL = os.getenv("BOVISION_BACKEND_URL", "http://10.33.109.63")
CAM_ID = os.getenv("BOVISION_CAM_ID", "cam-01")

MAX_ID = 30        # ID yang ditampilkan selalu 1..MAX_ID (juga batas jumlah deteksi per frame)
ID_TTL = 150       # slot ID dibebaskan jika tidak terlihat selama N frame yang diproses

_LAST_SCRIPT_MTIME = _SCRIPT_FILE.stat().st_mtime if _SCRIPT_FILE.is_file() else 0.0
_CLAHE = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))


def ensure_local_mediamtx_running(rtsp_src: str):
    """
    Karena sekarang main.py jalan di VPS (bukan di laptop), fungsi ini memastikan
    mediamtx.exe tetap otomatis dinyalakan di laptop agar siap menerima stream RTSP dari STB via Tailscale.
    """
    if os.name != "nt":
        return
    src_lower = (rtsp_src or "").lower()
    if "localhost:8554" not in src_lower and "127.0.0.1:8554" not in src_lower:
        return

    # Cek apakah port 8554 sudah aktif mendengarkan
    try:
        with socket.create_connection(("127.0.0.1", 8554), timeout=0.5):
            return
    except OSError:
        pass

    mtx_candidates = [
        r"D:\tumbal\mediamtx_v1.21.1_windows_amd64\mediamtx.exe",
        str(_SCRIPT_FILE.parent.parent / "mediamtx.exe"),
        str(_SCRIPT_FILE.parent / "mediamtx.exe"),
        r"D:\mediamtx\mediamtx.exe",
        r"C:\mediamtx\mediamtx.exe",
    ]
    for mp in mtx_candidates:
        if os.path.isfile(mp):
            try:
                creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
                subprocess.Popen(
                    [mp],
                    cwd=os.path.dirname(mp),
                    creationflags=creation_flags,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                print(f"[AUTO-START] MediaMTX dijalankan otomatis dari: {mp} (Port 8554 siap menerima STB)")
                time.sleep(1.0)
            except Exception as e:
                print(f"[WARN] Gagal menjalankan MediaMTX otomatis: {e}")
            return


ensure_local_mediamtx_running(SOURCE)


def detect_is_night_ir(frame) -> bool:
    """
    Deteksi otomatis apakah kamera sedang mode Malam (Infrared Hitam-Putih) atau Siang (Berwarna).
    Saat IR malam aktif, saturasi warna rata-rata frame mendekati 0 (< 14).
    """
    small = frame[::8, ::8]
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    mean_sat = float(hsv[:, :, 1].mean())
    return mean_sat < 14.0


def enhance_night_ir_frame(frame):
    """
    Penjernih kontras khusus Malam Hari (CLAHE pada channel Luminance):
    - Menerangkan sapi di area bayangan gelap (pojok kiri bawah)
    - Meredam silau lampu IR berlebih (kanan depan) agar batas antar sapi yang berdempetan terlihat jelas.
    """
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    l_enh = _CLAHE.apply(l_ch)
    merged = cv2.merge((l_enh, a_ch, b_ch))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def pick_weights(custom_weights=None):
    w_target = custom_weights if custom_weights is not None else (os.getenv("BOVISION_WEIGHTS") or WEIGHTS)
    if not w_target:
        raise FileNotFoundError("WEIGHTS kosong! Isi nama file model di variabel WEIGHTS.")
    p = Path(w_target)
    if p.is_file():
        return p
    local_p = _SCRIPT_FILE.parent / p
    if local_p.is_file():
        return local_p
    raise FileNotFoundError(f"File model '{w_target}' tidak ditemukan di '{_SCRIPT_FILE.parent}'!")


weights_path = pick_weights()
print("Memakai bobot:", weights_path.resolve(), "| diubah:", time.ctime(weights_path.stat().st_mtime))

device = 0 if torch.cuda.is_available() else "cpu"
model = YOLO(str(weights_path))
names = model.names

id_map = {}          # ID asli dari tracker -> slot 1..MAX_ID
slot_last = {}       # slot -> step terakhir terlihat
slot_hits = {}       # slot -> jumlah frame konsisten terdeteksi (anti-flicker halu)
slot_history = {}    # slot -> deque riwayat (cls_id, conf_val) untuk majority voting


def check_hot_reload():
    """Otomatis reload bobot model, CONF, CONF_NIGHT, IMGSZ, & BACKEND_URL saat file infer_rtsp.py di-save (Ctrl+S)."""
    global _LAST_SCRIPT_MTIME, WEIGHTS, CONF, CONF_NIGHT, IMGSZ, BACKEND_URL, weights_path, model, names, _resolved_push_endpoint
    try:
        mtime = _SCRIPT_FILE.stat().st_mtime
        if mtime == _LAST_SCRIPT_MTIME:
            return
        _LAST_SCRIPT_MTIME = mtime
        src_text = _SCRIPT_FILE.read_text(encoding="utf-8", errors="ignore")
        m_w_line = re.search(r'^\s*WEIGHTS\s*=\s*(.+)$', src_text, re.M)
        m_w = None
        if m_w_line:
            w_quotes = re.findall(r'[rR]?["\']([^"\']+)["\']', m_w_line.group(1))
            if w_quotes:
                m_w = w_quotes[-1]
        m_c = re.search(r'^\s*CONF\s*=\s*([0-9.]+)', src_text, re.M)
        m_cn = re.search(r'^\s*CONF_NIGHT\s*=\s*([0-9.]+)', src_text, re.M)
        m_sz = re.search(r'^\s*IMGSZ\s*=\s*([0-9]+)', src_text, re.M)
        m_b = re.search(r'^\s*BACKEND_URL\s*=\s*(?:os\.getenv\([^,]+,\s*)?["\']([^"\']+)["\']', src_text, re.M)
        if m_c:
            CONF = float(m_c.group(1))
        if m_cn:
            CONF_NIGHT = float(m_cn.group(1))
        if m_sz:
            IMGSZ = int(m_sz.group(1))
        if m_b and not os.getenv("BOVISION_BACKEND_URL"):
            new_b = m_b.group(1).strip()
            if new_b and new_b != BACKEND_URL:
                BACKEND_URL = new_b
                _resolved_push_endpoint = None
                print(f"[HOT-RELOAD] Target VPS BACKEND_URL diubah ke: {BACKEND_URL}")
        if m_w and not os.getenv("BOVISION_WEIGHTS"):
            new_w_str = m_w.strip()
            new_w_path = pick_weights(new_w_str)
            if new_w_path.resolve() != weights_path.resolve():
                print(f"\n[HOT-RELOAD] Mendeteksi perubahan WEIGHTS -> Memuat model baru: {new_w_path.name} ...")
                new_model = YOLO(str(new_w_path))
                weights_path = new_w_path
                WEIGHTS = str(new_w_path)
                model = new_model
                names = new_model.names
                id_map.clear()
                slot_last.clear()
                slot_hits.clear()
                slot_history.clear()
                print(f"[HOT-RELOAD] Sukses berganti ke model: {weights_path.resolve()} (CONF={CONF}, CONF_NIGHT={CONF_NIGHT}, IMGSZ={IMGSZ})\n")
    except Exception as e:
        print(f"[HOT-RELOAD] Gagal memuat ulang konfigurasi: {e}")


def expire(step):
    for tid, s in list(id_map.items()):
        if step - slot_last[s] > ID_TTL:
            del id_map[tid]
            del slot_last[s]
            slot_hits.pop(s, None)
            slot_history.pop(s, None)


def get_slot(tid, step):
    """Petakan ID tracker (bisa terus naik: 41, 57, ...) ke slot 1..MAX_ID."""
    if tid not in id_map:
        used = set(id_map.values())
        free = [s for s in range(1, MAX_ID + 1) if s not in used]
        if free:
            s = free[0]
        else:
            s = min(slot_last, key=slot_last.get)
            for k, v in list(id_map.items()):
                if v == s:
                    del id_map[k]
        id_map[tid] = s
    s = id_map[tid]
    slot_last[s] = step
    return s


COLORS = [(60, 180, 75), (230, 120, 30), (40, 190, 230), (200, 60, 200), (60, 60, 230), (200, 200, 60)]
FONT = cv2.FONT_HERSHEY_SIMPLEX


def draw_detections(frame, dets):
    """Gambar semua box + label (ID, kelas, confidence) di atas frame."""
    vis = frame.copy()
    scale = max(vis.shape[1] / 1280, 0.6)
    th = max(2, int(2 * scale))
    fs = 0.6 * scale
    for slot, cls, name, conf, x1, y1, x2, y2 in dets:
        color = COLORS[cls % len(COLORS)]
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, th)
        text = f"#{slot if slot else '?'} {name} {conf:.2f}"
        (tw, tht), base = cv2.getTextSize(text, FONT, fs, max(1, th - 1))
        ty = y1 - 6 if y1 - tht - 12 > 0 else y1 + tht + 8
        cv2.rectangle(vis, (x1, ty - tht - 6), (x1 + tw + 8, ty + base), color, -1)
        cv2.putText(vis, text, (x1 + 4, ty), FONT, fs, (255, 255, 255), max(1, th - 1), cv2.LINE_AA)
    return vis


# ==============================================================================
# 1. THREAD PEMBACA RTSP TANPA BUFFER (ZERO-LAG LATEST FRAME GRABBER)
# ==============================================================================
class RTSPLatestFrameGrabber:
    """
    Membaca frame dari RTSP secara kontinu di thread terpisah dan selalu membuang
    antrean buffer lama, sehingga frame yang diambil selalu 100% real-time (0 delay).
    """
    def __init__(self, src):
        self.src = src
        self.lock = threading.Lock()
        self.latest_frame = None
        self.frame_id = 0
        self.connected = False
        self.running = True
        threading.Thread(target=self._reader_loop, daemon=True).start()

    def _reader_loop(self):
        while self.running:
            cap = cv2.VideoCapture(self.src, cv2.CAP_FFMPEG)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            if not cap.isOpened():
                self.connected = False
                print("Gagal membuka stream RTSP, coba lagi 2 detik...")
                time.sleep(2)
                continue

            self.connected = True
            print(f"Terhubung ke stream RTSP ({self.src}) -> Mode Real-Time Zero-Buffer Aktif!")
            while self.running:
                ok, frame = cap.read()
                if not ok or frame is None:
                    self.connected = False
                    break
                with self.lock:
                    self.latest_frame = frame
                    self.frame_id += 1

            cap.release()
            print("Stream RTSP terputus, menyambung ulang...")
            time.sleep(1.5)

    def get_latest(self):
        with self.lock:
            return self.latest_frame, self.frame_id


# ==============================================================================
# 2. THREAD PENGIRIM KE WEBSITE VPS (AUTO-DISCOVERY PORT + HTTP KEEP-ALIVE)
# ==============================================================================
_latest_push_data = None
_push_event = threading.Event()
_push_lock = threading.Lock()
_resolved_push_endpoint = None


def _build_vps_candidates(raw_url: str) -> list[str]:
    """
    Menyusun kandidat URL VPS jika user hanya menulis IP/domain tanpa port
    (otomatis mencoba port 80 Nginx/Apache, port 8000 FastAPI langsung, dan port 8080).
    """
    u = (raw_url or "").strip().rstrip("/")
    if not u:
        return ["http://10.33.109.63", "http://10.33.109.63:8000"]
    if "://" not in u:
        u = f"http://{u}"
    parsed = urlparse(u)
    scheme = parsed.scheme or "http"
    host = parsed.hostname or "10.33.109.63"
    if parsed.port:
        cands = [f"{scheme}://{host}:{parsed.port}"]
        if parsed.port != 80:
            cands.append(f"{scheme}://{host}")
        if parsed.port != 8000:
            cands.append(f"{scheme}://{host}:8000")
        return cands
    return [
        f"{scheme}://{host}",
        f"{scheme}://{host}:8000",
        f"{scheme}://{host}:8080",
    ]


def _discover_vps_endpoint(session: requests.Session, raw_url: str) -> str:
    """Mencari port VPS yang aktif menjalankan backend BOVISION (/api/telemetry atau /api/logs)."""
    candidates = _build_vps_candidates(raw_url)
    for base in candidates:
        try:
            r = session.get(f"{base}/api/telemetry", timeout=(1.8, 2.5))
            if r.status_code == 200:
                data = r.json()
                if isinstance(data, dict) and ("cam_id" in data or "online" in data):
                    print(f"[VPS-DISCOVERY] Backend BOVISION ditemukan aktif di: {base} ✅")
                    return f"{base}/api/yolo/push"
        except Exception:
            pass
        try:
            r2 = session.get(f"{base}/api/logs?limit=1", timeout=(1.8, 2.5))
            if r2.status_code == 200 and isinstance(r2.json(), list):
                print(f"[VPS-DISCOVERY] Server BOVISION ditemukan di: {base} (mengecek /api/yolo/push...)")
                return f"{base}/api/yolo/push"
        except Exception:
            pass
    return f"{candidates[0]}/api/yolo/push"


def _backend_push_worker():
    """
    Mengirim stream JPEG 1280x720 + metadata deteksi ke VPS secara non-blocking
    menggunakan HTTP Keep-Alive dan auto-reconnect dengan diagnostik jelas.
    """
    global _latest_push_data, _resolved_push_endpoint, JPEG_QUALITY
    session = requests.Session()
    vps_connected = False
    last_warn_ts = 0.0

    while True:
        _push_event.wait()
        _push_event.clear()
        with _push_lock:
            payload = _latest_push_data
            _latest_push_data = None
        if not payload:
            continue

        if not _resolved_push_endpoint:
            _resolved_push_endpoint = _discover_vps_endpoint(session, BACKEND_URL)

        jpeg_bytes, meta_json = payload
        try:
            resp = session.post(
                _resolved_push_endpoint,
                data=jpeg_bytes,
                headers={
                    "Content-Type": "image/jpeg",
                    "X-Yolo-Meta": meta_json,
                },
                timeout=(2.5, 3.5),
            )
            if resp.status_code == 200:
                if not vps_connected:
                    vps_connected = True
                    print(f"[VPS-LIVE] Terhubung! Frame YOLO & deteksi real-time mengalir ke {_resolved_push_endpoint} 🚀")
            elif resp.status_code == 413:
                if JPEG_QUALITY > 50:
                    JPEG_QUALITY = 50
                    print(f"[VPS-WARN] Nginx VPS mengembalikan HTTP 413 (Payload Too Large). Otomatis menurunkan JPEG_QUALITY ke {JPEG_QUALITY}.")
            elif resp.status_code == 404:
                now_w = time.time()
                if now_w - last_warn_ts >= 6.0:
                    last_warn_ts = now_w
                    print(
                        f"[VPS-ERROR] HTTP 404 pada {_resolved_push_endpoint} — "
                        f"Backend di VPS belum memiliki route /api/yolo/push. Minta teman git pull main.py terbaru di VPS!"
                    )
                vps_connected = False
            else:
                now_w = time.time()
                if now_w - last_warn_ts >= 6.0:
                    last_warn_ts = now_w
                    print(f"[VPS-WARN] Respon tak terduga dari {_resolved_push_endpoint}: HTTP {resp.status_code}")
                vps_connected = False
        except Exception as e:
            vps_connected = False
            now_w = time.time()
            if now_w - last_warn_ts >= 6.0:
                last_warn_ts = now_w
                print(
                    f"[VPS-WAIT] Gagal menjangkau VPS ({_resolved_push_endpoint}): {type(e).__name__}. "
                    f"Pastikan laptop terhubung ke jaringan/VPN yang bisa mengakses {BACKEND_URL}."
                )
                # Coba cari ulang port jika sebelumnya terputus
                _resolved_push_endpoint = None


threading.Thread(target=_backend_push_worker, daemon=True).start()


def push_to_website(vis_frame, dets, fps):
    """Encode frame 1280x720 ke JPEG ringan dan jadwalkan kirim ke website."""
    global _latest_push_data
    try:
        h, w = vis_frame.shape[:2]
        if w != 1280 or h != 720:
            web_frame = cv2.resize(vis_frame, (1280, 720), interpolation=cv2.INTER_LINEAR)
        else:
            web_frame = vis_frame
        ok, buf = cv2.imencode(".jpg", web_frame, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
        if not ok:
            return
        meta = {
            "cam_id": CAM_ID,
            "fps": round(fps, 1),
            "detections": [
                {
                    "slot": slot,
                    "tag_number": f"COW-{slot:02d}" if slot else "COW-??",
                    "cls_id": cls_id,
                    "behavior": name,
                    "confidence": f"{conf * 100:.1f}%",
                    "conf_val": round(conf, 3),
                    "bbox": [x1, y1, x2, y2],
                }
                for (slot, cls_id, name, conf, x1, y1, x2, y2) in dets
            ],
        }
        with _push_lock:
            _latest_push_data = (buf.tobytes(), json.dumps(meta))
        _push_event.set()
    except Exception:
        pass


# ==============================================================================
# 3. THREAD INFERENSI YOLO (TERPISAH DARI RENDER VIDEO AGAR VIDEO TETAP 25 FPS)
# ==============================================================================
grabber = RTSPLatestFrameGrabber(SOURCE)
dets_lock = threading.Lock()
current_dets = []
yolo_fps = 15.0


def _yolo_inference_worker():
    """
    Menjalankan model.track() selalu pada frame paling baru dari RTSP.
    Dengan memisahkan thread YOLO dari thread video, video di website tetap lancar 25 FPS
    tanpa tertahan waktu komputasi CPU/GPU YOLO.
    """
    global current_dets, yolo_fps
    step = 0
    last_processed_id = -1
    last_t = time.time()
    last_reload_check = 0.0

    while True:
        if time.time() - last_reload_check >= 1.0:
            last_reload_check = time.time()
            check_hot_reload()

        frame, fid = grabber.get_latest()
        if frame is None or fid == last_processed_id:
            time.sleep(0.005)
            continue

        last_processed_id = fid
        step += 1

        # Deteksi Otomatis Mode Siang vs Malam (IR)
        is_night = detect_is_night_ir(frame)
        active_conf = CONF_NIGHT if is_night else CONF
        infer_frame = enhance_night_ir_frame(frame) if is_night else frame

        res = model.track(
            infer_frame,
            persist=True,
            tracker="bytetrack.yaml",
            conf=active_conf,
            iou=IOU_NMS,
            agnostic_nms=True,
            imgsz=IMGSZ,
            max_det=MAX_ID,
            device=device,
            verbose=False,
        )[0]
        expire(step)

        fh, fw = frame.shape[:2]
        lying_cls_id = next((k for k, v in names.items() if v.lower().strip() in ("lying down", "lying")), 1)

        raw_candidates = []
        for b in res.boxes:
            cls_id = int(b.cls.item())
            conf_val = float(b.conf.item())
            x1, y1, x2, y2 = (int(v) for v in b.xyxy[0])
            bw = max(x2 - x1, 1)
            bh = max(y2 - y1, 1)
            cx = (x1 + x2) * 0.5
            cy = (y1 + y2) * 0.5

            # 1. Filter Geometri Dasar (abaikan noise kecil, pagar penuh, atau area pohon atas tembok)
            if bw < 24 or bh < 22:
                continue
            if bw > int(fw * 0.68) or bh > int(fh * 0.78):
                continue
            aspect = bw / float(bh)
            if aspect < 0.25 or aspect > 4.0:
                continue
            if y2 < int(fh * 0.16):  # Di atas tembok belakang kandang (area pepohonan)
                continue

            # 2. Masking KHUSUS Tiang Tembok Beton Putih Kiri Depan (#13)
            # Area jeruji besi depan (x > 38% lebar layar) TETAP DIBIARKAN TERBUKA agar sapi di balik jeruji besi tetap aman terdeteksi!
            if (0.20 * fw <= cx <= 0.38 * fw) and (y1 >= 0.58 * fh) and (y2 >= 0.85 * fh):
                continue

            # 3. Kalibrasi Postur Perspektif Lantai (Koreksi 'stand' -> 'lying down' jika sapi sebenarnya duduk/berbaring)
            cls_name_lower = names.get(cls_id, "").lower().strip()
            if cls_name_lower in ("stand", "standing"):
                y2_ratio = y2 / float(fh)
                bh_ratio = bh / float(fh)
                # Tinggi minimum sapi berdiri tegak berdasarkan jarak perspektif lantai (y2_ratio)
                min_standing_bh_ratio = 0.155 + 0.26 * max(0.0, y2_ratio - 0.38)
                # Jika kotak terlalu pendek untuk ukuran sapi berdiri di titik lantai tersebut, atau bentuknya melebar/kotak pendek
                if (bh_ratio < min_standing_bh_ratio and aspect >= 0.82) or (aspect >= 1.25 and bh_ratio < 0.24):
                    cls_id = lying_cls_id
                elif is_night and conf_val < 0.42 and (cx > 0.55 * fw and y2_ratio < 0.58):
                    cls_id = lying_cls_id

            tid = int(b.id.item()) if b.id is not None else None
            raw_candidates.append((tid, cls_id, conf_val, x1, y1, x2, y2))

        # 4. Deduplikasi Kotak Tumpang-Tindih (Mencegah 1 sapi punya 2 kotak seperti #4 dan #16)
        raw_candidates.sort(key=lambda item: item[2], reverse=True)
        filtered_candidates = []
        for cand in raw_candidates:
            _, _, _, cx1, cy1, cx2, cy2 = cand
            c_area = max((cx2 - cx1) * (cy2 - cy1), 1)
            is_dup = False
            for kept in filtered_candidates:
                _, _, _, kx1, ky1, kx2, ky2 = kept
                ix1, iy1 = max(cx1, kx1), max(cy1, ky1)
                ix2, iy2 = min(cx2, kx2), min(cy2, ky2)
                if ix2 > ix1 and iy2 > iy1:
                    inter = (ix2 - ix1) * (iy2 - iy1)
                    k_area = max((kx2 - kx1) * (ky2 - ky1), 1)
                    iou_val = inter / float(c_area + k_area - inter)
                    contain_val = inter / float(min(c_area, k_area))
                    if iou_val > 0.38 or contain_val > 0.62:
                        is_dup = True
                        break
            if not is_dup:
                filtered_candidates.append(cand)

        new_dets = []
        for tid, cls_id, conf_val, x1, y1, x2, y2 in filtered_candidates:
            slot = get_slot(tid, step) if tid is not None else None

            if slot is not None:
                slot_hits[slot] = slot_hits.get(slot, 0) + 1
                hist = slot_history.setdefault(slot, deque(maxlen=VOTE_WINDOW))
                hist.append((cls_id, conf_val))

                # Stabilizer Perilaku (Confidence-Weighted Majority Voting dari N frame terakhir)
                score_by_cls = {}
                for h_cls, h_conf in hist:
                    score_by_cls[h_cls] = score_by_cls.get(h_cls, 0.0) + h_conf
                stable_cls = max(score_by_cls, key=score_by_cls.get)
            else:
                if conf_val < (active_conf + 0.12):
                    continue
                stable_cls = cls_id

            new_dets.append((slot, stable_cls, names[stable_cls], conf_val, x1, y1, x2, y2))
            mode_tag = "NIGHT-IR" if is_night else "DAY"
            print(f"[{mode_tag}] cow#{slot if slot else '?'}: {names[stable_cls]} ({conf_val:.2f})")

        now_t = time.time()
        dt = max(now_t - last_t, 1e-3)
        last_t = now_t
        with dets_lock:
            current_dets = new_dets
            yolo_fps = 0.8 * yolo_fps + 0.2 * (1.0 / dt)


threading.Thread(target=_yolo_inference_worker, daemon=True).start()


# ==============================================================================
# 4. MAIN LOOP: RENDER VIDEO REAL-TIME (25 FPS) KE WEBSITE & WINDOW OPENCV
# ==============================================================================
last_rendered_id = -1
frame_interval = 1.0 / TARGET_STREAM_FPS
stream_fps_ema = float(TARGET_STREAM_FPS)
last_render_t = time.time()

while True:
    t0 = time.time()
    frame, fid = grabber.get_latest()
    if frame is None or fid == last_rendered_id:
        if SHOW:
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        time.sleep(0.005)
        continue

    last_rendered_id = fid
    with dets_lock:
        dets_snapshot = list(current_dets)

    now_t = time.time()
    stream_fps_ema = 0.9 * stream_fps_ema + 0.1 * (1.0 / max(now_t - last_render_t, 1e-3))
    last_render_t = now_t

    # Gambar kotak deteksi terbaru di atas frame live detik ini juga
    vis = draw_detections(frame, dets_snapshot)
    push_to_website(vis, dets_snapshot, stream_fps_ema)

    if SHOW:
        h, w = vis.shape[:2]
        vis_show = cv2.resize(vis, (960, int(h * 960 / w)))
        cv2.imshow("CBVD5 RTSP", vis_show)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            cv2.destroyAllWindows()
            raise SystemExit

    elapsed = time.time() - t0
    if elapsed < frame_interval:
        time.sleep(frame_interval - elapsed)
