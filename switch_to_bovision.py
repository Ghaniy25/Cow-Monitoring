import os
import sys
import time
import subprocess
import urllib.request

WORKSPACE_DIR = r"d:\project\pmld 2026\Cow-Monitoring-CV"
TS_EXE = r"C:\Program Files\Tailscale\tailscale.exe"

def main():
    print("=== [1/4] Menghentikan proses lama (Port 8000 & infer_rtsp background lama) ===")
    try:
        import psutil
        my_pid = os.getpid()
        for p in psutil.process_iter(["pid", "cmdline"]):
            try:
                if p.info["pid"] == my_pid:
                    continue
                cmd = " ".join(p.info.get("cmdline") or []).lower()
                if any(k in cmd for k in ["infer_rtsp.py", "start_tunnel_vps", "backend.main:app", "cloud dan amj", "main.py"]):
                    print(f"Menghentikan proses lama PID {p.info['pid']}")
                    p.kill()
            except Exception:
                pass
    except Exception:
        pass
    ps_kill = (
        "Get-NetTCPConnection -LocalPort 8000 -State Listen -ErrorAction SilentlyContinue | "
        "ForEach-Object { Stop-Process -Id $_.OwningProcess -Force -ErrorAction SilentlyContinue }"
    )
    subprocess.run(["powershell", "-NoProfile", "-Command", ps_kill])
    time.sleep(1.5)

    print("=== [2/4] Menyalakan Server BOVISION (main.py) di Port 8000 Laptop ===")
    creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
    log_path = os.path.join(WORKSPACE_DIR, "bovision_server.log")
    log_file = open(log_path, "a", encoding="utf-8")
    proc = subprocess.Popen(
        [sys.executable, "main.py"],
        cwd=WORKSPACE_DIR,
        creationflags=creation_flags,
        stdout=log_file,
        stderr=log_file,
    )
    print(f"Server BOVISION berjalan di background (PID: {proc.pid})")

    print("=== [3/4] Mengarahkan Tailscale Funnel Laptop ke Port 8000 (BOVISION) ===")
    if os.path.isfile(TS_EXE):
        subprocess.run([TS_EXE, "funnel", "--bg", "8000"])

    print("=== [4/4] Memverifikasi http://127.0.0.1:8000/ ===")
    for i in range(12):
        time.sleep(1)
        try:
            with urllib.request.urlopen("http://127.0.0.1:8000/", timeout=2) as resp:
                html = resp.read().decode("utf-8", errors="ignore")
                if "BOVISION" in html:
                    print("\nSUKSES! Server BOVISION sudah aktif kembali di Port 8000 dan Tailscale Funnel!")
                    print("Silakan buka https://bovision.banteng-rankine.ts.net lalu tekan Ctrl + Shift + R.")
                    return
        except Exception:
            pass

    print("\nProses startup BOVISION selesai. Cek bovision_server.log jika diperlukan.")

if __name__ == "__main__":
    main()
