"""Persistent local control panel. The native CARLA client runs separately."""

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import queue
import socket
import subprocess
import sys
import threading
import time
import webbrowser

import numpy as np

from carla_worker import CarlaWorker
from runtime import ModelStore


ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT / "dashboard"
DEFAULT_CONFIG = {
    "mode": "carla", "scenario": "highway", "frequency": 10, "algorithm": "best",
    "weather": "clear", "density": 6, "target_speed_kmh": 40, "signal": "auto", "ego_route": "straight",
    "camera_view": "chase", "host": "127.0.0.1", "port": 2000,
}


def json_safe(value):
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    return value


class PanelServer(ThreadingHTTPServer):
    # Windows' SO_REUSEADDR can allow two panel processes to bind the same port.
    allow_reuse_address = os.name != "nt"

    def server_bind(self):
        if os.name == "nt":
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


def port_is_open(config):
    try:
        with socket.create_connection((config["host"], config["port"]), timeout=1):
            return True
    except OSError:
        return False


def stop_unresponsive_carla(root, port):
    """Stop only the verified local CARLA installation currently holding the RPC port."""
    if os.name != "nt":
        raise RuntimeError("CARLA portunda yanıt vermeyen sunucuyu kapatıp tekrar deneyin.")
    script = r"""
$ErrorActionPreference = 'Stop'
$root = [IO.Path]::GetFullPath($env:VBG_CARLA_ROOT)
$launcher = Join-Path $root 'CarlaUE4.exe'
$shipping = Join-Path $root 'CarlaUE4\Binaries\Win64\CarlaUE4-Win64-Shipping.exe'
$port = [int]$env:VBG_CARLA_PORT
$owners = @(Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue |
    Select-Object -ExpandProperty OwningProcess -Unique)
$verified = @()
foreach ($owner in $owners) {
    $process = Get-CimInstance Win32_Process -Filter "ProcessId = $owner"
    if ($process.ExecutablePath -ne $shipping -and $process.ExecutablePath -ne $launcher) {
        throw 'The port is owned by a different application.'
    }
    $verified += $process.ProcessId
    if ($process.ExecutablePath -eq $shipping) {
        $parent = Get-CimInstance Win32_Process -Filter "ProcessId = $($process.ParentProcessId)"
        if ($parent.ExecutablePath -eq $launcher) { $verified += $parent.ProcessId }
    }
}
foreach ($processId in ($verified | Select-Object -Unique)) {
    Stop-Process -Id $processId -Force -ErrorAction SilentlyContinue
}
"""
    environment = {**os.environ, "VBG_CARLA_ROOT": str(root.resolve()), "VBG_CARLA_PORT": str(port)}
    result = subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", script],
                            capture_output=True, text=True, timeout=30, env=environment,
                            creationflags=subprocess.CREATE_NO_WINDOW)
    if result.returncode:
        raise RuntimeError("CARLA portu açık fakat sunucu yanıt vermiyor. Portu kullanan yerel CARLA süreci doğrulanamadı.")


class Controller:
    """Queue simulator commands without blocking status requests or the web server."""

    def __init__(self):
        self.store = ModelStore()
        self.config = dict(DEFAULT_CONFIG)
        self.lock = threading.RLock()
        self.engine = CarlaWorker(self.config)
        self.commands = queue.Queue()
        self.running = False
        self.busy = False
        self.stopping = False
        self.message = "CARLA sunucusunu başlatın veya çalışan sunucuya bağlanın."
        self.error = None
        self.state_cache = self.engine.cached
        self.history = []
        self.server_process = None
        self.worker = threading.Thread(target=self._loop, daemon=True, name="panel-command-loop")
        self.worker.start()

    def _loop(self):
        last_health = time.monotonic()
        while not self.stopping:
            start = time.monotonic()
            try:
                action = self.commands.get(timeout=0.02 if self.running else 0.10)
            except queue.Empty:
                action = None
            if action is not None:
                self._perform(action)
                continue
            with self.lock:
                running = self.running and not self.busy
                check_health = self.engine.connected and not self.busy and not running
                config = dict(self.config)
            if running:
                try:
                    state = self.engine.step(config)
                    with self.lock:
                        self.state_cache = state
                        decision = state["decision"]
                        if not self.history or self.history[0]["action"] != decision["action"]:
                            self.history.insert(0, {"time_s": state["time_s"], "action": decision["action"], "reason": decision["reason"]})
                            self.history = self.history[:12]
                except Exception as error:
                    with self.lock:
                        self.state_cache = self.engine.cached
                        self.running = False
                        self.error = str(error)
                        self.message = "Senaryo durdu. Panel açık; bağlantıyı kontrol edip yeniden başlayabilirsiniz."
            elif check_health and time.monotonic() - last_health >= 5:
                last_health = time.monotonic()
                try:
                    self.engine.ping(config)
                except RuntimeError as error:
                    with self.lock:
                        self.state_cache = self.engine.cached
                        self.running = False
                        self.error = str(error)
                        self.message = "CARLA bağlantısı kesildi. Sunucuyu tekrar başlatabilirsiniz."
            time.sleep(max(0.005, 0.1 - (time.monotonic() - start)))

    def state(self):
        with self.lock:
            return {**self.state_cache, "config": dict(self.config), "running": self.running, "busy": self.busy,
                    "connected": self.engine.connected, "scene_ready": self.engine.scene_ready,
                    "message": self.message, "error": self.error, "decision_history": list(self.history)}

    def meta(self):
        data_summary = json.loads((ROOT / "results" / "data_summary.json").read_text(encoding="utf-8"))
        learning = json.loads((ROOT / "results" / "learning_summary.json").read_text(encoding="utf-8"))
        metrics = []
        for record in self.store.metrics:
            if record["algorithm"] not in ("knn", "tree", "linear"):
                continue
            metrics.append({"task": record["task"], "frequency": record["frequency"], "algorithm": record["algorithm"],
                            "test_f1": record["test"].get("macro_f1"), "test_accuracy": record["test"].get("accuracy"),
                            "test_mae_mps": record["test"].get("mae_mps"), "test_r2": record["test"].get("r2")})
        return {"metrics": metrics, "data": data_summary, "learning": learning["tasks"], "features": self.store.manifest["feature_names"]}

    def _enqueue(self, action, message, *, pause=True):
        if self.busy:
            self.message = "Mevcut CARLA işlemi tamamlanıyor."
            return
        self.busy = True
        if pause:
            self.running = False
        self.error = None
        self.message = message
        self.commands.put(action)

    def configure(self, changes):
        allowed = {"scenario": {"highway", "urban"}, "frequency": {2, 5, 10}, "algorithm": {"best", "knn", "tree"},
                   "weather": {"clear", "rain", "fog", "night"}, "signal": {"auto", "red", "green"},
                   "ego_route": {"straight", "left", "right"}, "camera_view": {"chase", "hood", "overhead"}}
        with self.lock:
            if self.busy:
                return self.state()
            new = dict(self.config)
            for key, value in changes.items():
                if key not in new or key == "mode":
                    raise ValueError(f"Bilinmeyen ayar: {key}")
                if key in allowed and value not in allowed[key]:
                    raise ValueError(f"Geçersiz {key}: {value}")
                if key == "density" and (not isinstance(value, int) or not 0 <= value <= 24):
                    raise ValueError("Trafik yoğunluğu 0–24 arasında olmalıdır.")
                if key == "target_speed_kmh" and (not isinstance(value, (float, int)) or not 10 <= value <= 90):
                    raise ValueError("Hedef hız 10–90 km/saat arasında olmalıdır.")
                if key == "port" and (not isinstance(value, int) or not 1 <= value <= 65535):
                    raise ValueError("CARLA portu geçersiz.")
                if key == "host" and (not isinstance(value, str) or not value or len(value) > 253):
                    raise ValueError("CARLA adresi geçersiz.")
                new[key] = value
            if self.engine.connected and (new["host"], new["port"]) != (self.config["host"], self.config["port"]):
                raise ValueError("Sunucu adresini değiştirmek için önce bağlantıyı ayırın.")
            scenario_changed = new["scenario"] != self.config["scenario"]
            refresh = any(new[key] != self.config[key] for key in ("frequency", "algorithm", "camera_view"))
            self.config = new
            self.error = None
            if scenario_changed and self.engine.scene_ready:
                self.history.clear()
                self._enqueue("stop", "Eski senaryo temizleniyor. Yeni harita için Başlat düğmesini kullanın.")
            elif refresh and self.engine.scene_ready and not self.running:
                self._enqueue("refresh", "Kamera ve tahmin ayarları güncelleniyor.")
            return self.state()

    def _launch_server(self, config):
        installed = Path.home() / "CARLA" / "0.9.16"
        bundled = ROOT / "simulator" / "CARLA_0.9.16"
        root = Path(os.environ.get("CARLA_ROOT") or (installed if (installed / "CarlaUE4.exe").is_file() else bundled))
        executable = root / "CarlaUE4.exe"
        local = config["host"].lower() in ("127.0.0.1", "localhost", "::1")
        if self.engine.connected:
            self.engine.close(config)
        if port_is_open(config):
            with self.lock:
                self.message = "Mevcut CARLA sunucusunun yanıtı kontrol ediliyor…"
            if self._wait_for_carla(config, 15):
                return "CARLA hazır ve bağlantı kuruldu. Başlat ile senaryoyu açın."
            if not local:
                raise RuntimeError("Uzak CARLA sunucusunun portu açık, ancak CARLA istemcisine yanıt vermiyor.")
            with self.lock:
                self.message = "Yanıt vermeyen yerel CARLA sunucusu yeniden başlatılıyor…"
            stop_unresponsive_carla(root, config["port"])
            self.server_process = None
            deadline = time.monotonic() + 10
            while port_is_open(config) and time.monotonic() < deadline:
                time.sleep(0.5)
            if port_is_open(config):
                raise RuntimeError("CARLA portu hâlâ kullanımda. Sunucu yeniden başlatılamadı.")
        elif not local:
            raise RuntimeError("Uzak CARLA sunucusuna ulaşılamıyor. Sunucuyu kendi bilgisayarında başlatın.")
        if not executable.is_file():
            raise RuntimeError("CARLA 0.9.16 sunucu paketi bulunamadı. CARLA_ROOT yolunu ayarlayın.")
        if self.server_process is None or self.server_process.poll() is not None:
            self.server_process = subprocess.Popen([str(executable), "-quality-level=Low", "-windowed", "-ResX=960", "-ResY=540",
                                                    f"-carla-rpc-port={config['port']}"], cwd=root)
        with self.lock:
            self.message = "CARLA açılıyor. Harita ve bağlantı hazır olana kadar bekleniyor…"
        if not self._wait_for_carla(config, 120):
            raise RuntimeError("CARLA başlatıldı ancak bağlantı zaman aşımına uğradı. Sunucuyu kontrol edip tekrar deneyin.")
        return "CARLA hazır ve bağlantı kuruldu. Başlat ile senaryoyu açın."

    def _wait_for_carla(self, config, seconds):
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline and not self.stopping:
            if port_is_open(config):
                try:
                    self.engine.connect(config)
                    return True
                except RuntimeError as error:
                    if "bu istemci 0.9.16" in str(error):
                        raise
            time.sleep(1)
        return False

    def _perform(self, action):
        with self.lock:
            config = dict(self.config)
        try:
            if action == "connect":
                version = self.engine.connect(config)
                message = f"CARLA {version} bağlandı. Başlat komutu senaryoyu kurar."
            elif action == "start":
                if not self.engine.connected:
                    raise RuntimeError("Önce CARLA sunucusuna bağlanın.")
                if not self.engine.scene_ready:
                    self.engine.reset(config)
                message = "Senaryo çalışıyor. Görüntü CARLA penceresindedir."
            elif action == "stop":
                self.engine.stop(config)
                message = "Senaryo durduruldu. CARLA ve panel bağlantısı açık."
            elif action == "reset":
                if not self.engine.connected:
                    raise RuntimeError("Önce CARLA sunucusuna bağlanın.")
                self.engine.reset(config)
                message = "Senaryo sıfırlandı. Başlat ile devam edin."
            elif action == "disconnect":
                self.engine.close(config)
                message = "CARLA ayrıldı. Panel çalışmaya devam ediyor."
            elif action == "launch":
                message = self._launch_server(config)
            elif action == "refresh":
                self.engine.refresh(config)
                message = "Kamera ve tahmin ayarları güncellendi."
            elif action in ("left", "right"):
                self.engine.maneuver(config, action)
                message = "Hedef araç manevra komutu aldı."
            elif action == "brake":
                self.engine.brake(config)
                message = "Hedef araç fren senaryosu değiştirildi."
            else:
                raise ValueError("Bilinmeyen test eylemi.")
            with self.lock:
                self.state_cache = self.engine.cached
                if action == "start":
                    self.running = True
                if action in ("stop", "reset", "disconnect"):
                    self.history.clear()
                self.message = message
                self.error = None
        except Exception as error:
            with self.lock:
                self.state_cache = self.engine.cached
                self.error = str(error)
                if action not in ("left", "right", "brake") or not self.engine.connected:
                    self.running = False
                self.message = "CARLA işlemi tamamlanamadı. Panel bağlantısı açık."
        finally:
            with self.lock:
                self.busy = False

    def action(self, action):
        with self.lock:
            if self.busy:
                return self.state()
            if action == "pause":
                self.running = False
                self.message = "Senaryo duraklatıldı. CARLA bağlantısı açık; Başlat ile devam edin."
                self.error = None
            elif action in ("start", "stop", "reset", "connect", "launch", "disconnect", "left", "right", "brake"):
                messages = {"start": "CARLA senaryosu hazırlanıyor…", "stop": "Senaryo durduruluyor…",
                            "reset": "CARLA senaryosu yeniden kuruluyor…", "connect": "CARLA bağlantısı kuruluyor…",
                            "launch": "CARLA sunucusu kontrol ediliyor…", "disconnect": "CARLA bağlantısı ayrılıyor…",
                            "left": "Sola manevra uygulanıyor…", "right": "Sağa manevra uygulanıyor…", "brake": "Fren komutu uygulanıyor…"}
                self._enqueue(action, messages[action], pause=action not in ("left", "right", "brake"))
            else:
                raise ValueError("Bilinmeyen panel eylemi.")
        return self.state()

    def close(self):
        with self.lock:
            self.stopping = True
            self.running = False
        self.worker.join(timeout=3)
        if self.worker.is_alive():
            self.engine._terminate(self.config)
        else:
            self.engine.close(self.config)


def make_handler(controller):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def send_json(self, payload, status=200):
            data = json.dumps(json_safe(payload), ensure_ascii=False, allow_nan=False).encode("utf-8")
            try:
                self.send_response(status)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path == "/api/state":
                self.send_json(controller.state())
                return
            if path == "/api/meta":
                self.send_json(controller.meta())
                return
            files = {"/": ("index.html", "text/html"), "/app.js": ("app.js", "text/javascript"), "/styles.css": ("styles.css", "text/css")}
            if path not in files:
                self.send_error(404)
                return
            filename, mime = files[path]
            data = (STATIC / filename).read_bytes()
            try:
                self.send_response(200)
                self.send_header("Content-Type", f"{mime}; charset=utf-8")
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass

        def do_POST(self):
            try:
                length = int(self.headers.get("Content-Length", 0))
                if length < 0 or length > 65536:
                    raise ValueError("Geçersiz istek boyutu.")
                payload = json.loads(self.rfile.read(length)) if length else {}
                if self.path == "/api/config":
                    self.send_json(controller.configure(payload))
                elif self.path == "/api/action":
                    self.send_json(controller.action(payload.get("action")))
                else:
                    self.send_error(404)
            except (ValueError, TypeError, AttributeError) as error:
                self.send_json({"error": str(error)}, 400)

    return Handler


def main():
    mp.freeze_support()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--open", action="store_true")
    parser.add_argument("--log-file", type=Path)
    args = parser.parse_args()
    if args.log_file or sys.stdout is None:
        path = args.log_file or ROOT / "logs" / "panel.log"
        path.parent.mkdir(parents=True, exist_ok=True)
        output = path.open("a", encoding="utf-8", buffering=1)
        sys.stdout = sys.stderr = output
    url = f"http://127.0.0.1:{args.port}"
    controller = Controller()
    try:
        server = PanelServer(("127.0.0.1", args.port), make_handler(controller))
    except OSError:
        controller.close()
        if args.open:
            webbrowser.open(url)
            return
        raise
    print(f"NGSIM / CARLA test paneli: {url}", flush=True)
    if args.open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        controller.close()


if __name__ == "__main__":
    main()
