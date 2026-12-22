"""Isolate the native CARLA client from the HTTP dashboard in a child process."""

import multiprocessing as mp

from runtime import ModelStore
from simulators import CarlaEngine


def idle_state(config, message="CARLA sunucusuna bağlanın."):
    return {
        "source": "CARLA", "connection": "Sunucu bağlı değil", "time_s": 0.0,
        "scene": {"kind": "carla", "road": config.get("scenario", "highway"), "vehicles": [],
                  "weather": config.get("weather", "clear"), "signal": "None", "spectator_view": config.get("camera_view", "chase")},
        "telemetry": {"ego_speed_kmh": None, "target_speed_kmh": None, "gap_m": None, "signal": "None",
                      "history": 0, "location": "CARLA"},
        "predictions": {"maneuver": None, "stop": None, "speed": None},
        "decision": {"action": "BAĞLANTI BEKLENİYOR", "reason": message, "target_speed_kmh": None, "rules": []},
    }


def _worker_main(connection):
    engine = CarlaEngine(ModelStore())
    config = {}
    try:
        while True:
            try:
                command, payload = connection.recv()
            except EOFError:
                break
            if "config" in payload:
                config = payload["config"]
            result = None
            try:
                if command == "connect":
                    result = engine.connect(payload["host"], payload["port"])
                elif command == "ping":
                    result = engine.client.get_server_version()
                elif command == "reset":
                    engine.reset(config)
                elif command == "step":
                    engine.step(config)
                elif command == "stop":
                    engine.stop_scene(config)
                elif command == "refresh":
                    engine.refresh_view_and_model(config)
                elif command == "maneuver":
                    engine.trigger_maneuver(payload["direction"])
                elif command == "brake":
                    engine.toggle_brake()
                elif command == "close":
                    engine.close()
                else:
                    raise ValueError(f"Unknown CARLA command: {command}")
                response = {"ok": True, "result": result}
            except Exception as error:
                response = {"ok": False, "error": str(error)}
            try:
                state = engine.state(config)
            except Exception:
                state = idle_state(config)
            response.update(state=state, connected=engine.world is not None, scene_ready=engine.ego is not None)
            connection.send(response)
            if command == "close":
                break
    finally:
        try:
            if engine.world is not None:
                engine.close()
        finally:
            connection.close()


class CarlaWorker:
    """Synchronous RPC to a separate native-client process with a cached state."""

    def __init__(self, config):
        self.process = None
        self.connection = None
        self.connected = False
        self.scene_ready = False
        self.cached = idle_state(config)

    def _spawn(self):
        context = mp.get_context("spawn")
        parent, child = context.Pipe()
        self.process = context.Process(target=_worker_main, args=(child,), name="ngsim-carla-client", daemon=True)
        self.process.start()
        child.close()
        self.connection = parent

    def _terminate(self, config):
        if self.connection is not None:
            self.connection.close()
        if self.process is not None:
            if self.process.is_alive():
                self.process.terminate()
            self.process.join(timeout=5)
        self.connection = self.process = None
        self.connected = self.scene_ready = False
        self.cached = idle_state(config, "CARLA istemcisi durdu. Panel çalışıyor; yeniden bağlanabilirsiniz.")

    def _request(self, command, config, timeout, **payload):
        if self.process is None or not self.process.is_alive():
            self._terminate(config)
            if command == "connect":
                self._spawn()
            else:
                raise RuntimeError("CARLA istemcisi bağlı değil. Bağlan düğmesini kullanın.")
        try:
            self.connection.send((command, {"config": config, **payload}))
            if not self.connection.poll(timeout):
                raise TimeoutError(f"CARLA {command} işlemi zaman aşımına uğradı.")
            response = self.connection.recv()
        except (OSError, EOFError, TimeoutError) as error:
            self._terminate(config)
            raise RuntimeError(f"CARLA istemcisi yanıt vermedi: {error}. Panel açık kaldı; yeniden bağlanabilirsiniz.") from error
        self.cached = response["state"]
        self.connected = response["connected"]
        self.scene_ready = response["scene_ready"]
        if not response["ok"]:
            raise RuntimeError(response["error"])
        return response["result"]

    def connect(self, config):
        if self.connected and self.process is not None and self.process.is_alive():
            return self.cached["connection"]
        try:
            return self._request("connect", config, 25, host=config["host"], port=config["port"])
        except RuntimeError:
            self._terminate(config)
            raise

    def ping(self, config):
        try:
            return self._request("ping", config, 12)
        except RuntimeError:
            self._terminate(config)
            raise

    def reset(self, config):
        if self.scene_ready:
            self.stop(config)
        self._request("reset", config, 150)
        return self.cached

    def step(self, config):
        self._request("step", config, 20)
        return self.cached

    def stop(self, config):
        if self.connected and self.scene_ready:
            self._request("stop", config, 30)
            stopped_state = self.cached
            # CARLA 0.9.16's native traffic-manager teardown can terminate
            # its Python process after returning. Reconnect with a fresh client.
            self._terminate(config)
            self.connect(config)
            self.cached = stopped_state
        return self.cached

    def refresh(self, config):
        if self.connected and self.scene_ready:
            self._request("refresh", config, 10)
        return self.cached

    def maneuver(self, config, direction):
        self._request("maneuver", config, 10, direction=direction)

    def brake(self, config):
        self._request("brake", config, 10)

    def close(self, config):
        if self.process is not None and self.process.is_alive():
            try:
                self._request("close", config, 30)
                self.process.join(timeout=3)
            except RuntimeError:
                pass
        self._terminate(config)
