"""Live UCI-HAR inference from Sensor Logger HTTP Push."""
import argparse
import json
import math
import threading
import time
import webbrowser
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import torch

from models.cnn import CNNBaseline
from models.proposed import ProposedHAR

ROOT = Path(__file__).resolve().parent
SENSORS = ("accelerometer", "gravity", "gyroscope")
PERIOD_NS = 20_000_000
WINDOW = 128
STRIDE_NS = 64 * PERIOD_NS

PAGE = """<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Live HAR</title><style>
body{font:20px system-ui;background:#102033;color:#edf5ff;max-width:760px;margin:7vh auto;padding:20px}
main{background:#1c3048;border-radius:18px;padding:28px}h1{font-size:clamp(32px,6vw,56px);margin:16px 0}
small{color:#a8c2de}progress{width:100%;height:22px}#detail{line-height:1.5}
</style></head><body><main><small>Human Activity Recognition</small>
<h1 id="label">Waiting for iPhone</h1><progress id="bar" max="1" value="0"></progress>
<p id="detail">Start a Sensor Logger session.</p><p id="top"></p><small id="model"></small></main>
<script>
async function update(){try{let r=await fetch('/status',{cache:'no-store'});let s=await r.json();
document.getElementById('label').textContent=s.label;
document.getElementById('bar').value=s.confidence||0;
document.getElementById('detail').textContent=s.detail;
document.getElementById('top').textContent=(s.top||[]).map(x=>x.label+' '+(100*x.probability).toFixed(1)+'%').join(' · ');
document.getElementById('model').textContent='Model: '+s.model;
}catch(e){document.getElementById('detail').textContent='Laptop receiver disconnected.'}}
setInterval(update,700);update();
</script></body></html>"""


class Predictor:
    def __init__(self, bundle):
        saved = torch.load(bundle, map_location="cpu", weights_only=True)
        self.name = saved["model"]
        self.labels = saved["labels"]
        self.mean = saved["mean"].float().numpy().reshape(1, 9)
        self.std = saved["std"].float().numpy().reshape(1, 9)
        if "standing_reference" not in saved:
            raise ValueError("Please export a new bundle using the updated Colab notebook for calibration.")
        self.reference = saved["standing_reference"].float().numpy().reshape(3)
        self.rotation = None
        if self.name == "cnn":
            self.model = CNNBaseline(9, len(self.labels), dropout=saved["dropout"])
        elif self.name in ("proposed_full", "proposed_base", "proposed_multiscale"):
            full = self.name == "proposed_full"
            self.model = ProposedHAR(9, len(self.labels), dropout=saved["dropout"],
                                     multi_scale=full or self.name == "proposed_multiscale",
                                     squeeze_excitation=full, temporal_attention=full)
        else:
            raise ValueError("Unsupported model in bundle: " + self.name)
        self.model.load_state_dict(saved["state_dict"])
        self.model.eval()
        self.lock = threading.Lock()
        self.reset()

    def reset(self):
        self.rotation = None
        self.samples = {s: deque(maxlen=3000) for s in SENSORS}
        self.last_end = None
        self.last_received = 0
        self.last_common_end = None
        self.result = None
        self.top = []
        self.session = None
        self.note = "Start Sensor Logger with accelerometer, gravity and gyroscope enabled."

    @staticmethod
    def align_gravity(source, target):
        """Proper rotation aligning two gravity directions."""
        a = source / np.linalg.norm(source)
        b = target / np.linalg.norm(target)
        cross = np.cross(a, b)
        dot = float(np.clip(np.dot(a, b), -1, 1))
        if dot < -0.9999:
            axis = np.cross(a, np.eye(3)[int(np.argmin(np.abs(a)))])
            axis /= np.linalg.norm(axis)
            return 2 * np.outer(axis, axis) - np.eye(3)
        k = np.array([[0, -cross[2], cross[1]],
                      [cross[2], 0, -cross[0]],
                      [-cross[1], cross[0], 0]])
        return np.eye(3) + k + k @ k / (1 + dot)

    def ingest(self, message):
        if not isinstance(message, dict) or not isinstance(message.get("payload"), list):
            return
        with self.lock:
            session = (message.get("deviceId"), message.get("sessionId"))
            if self.session is not None and session != self.session:
                self.reset()
            self.session = session
            for row in message["payload"]:
                if not isinstance(row, dict) or row.get("name") not in SENSORS:
                    continue
                try:
                    stamp = int(row["time"])
                    v = tuple(float(row["values"][axis]) for axis in "xyz")
                    if not all(math.isfinite(x) for x in v):
                        continue
                    self.samples[row["name"]].append((stamp, v))
                except (KeyError, TypeError, ValueError, OverflowError):
                    continue
            if not all(len(self.samples[s]) >= 2 for s in SENSORS):
                self.note = "Waiting for all three sensors: accelerometer, gravity, gyroscope."
                return
            # Sort and remove duplicate timestamps before interpolation.
            series = {}
            for sensor in SENSORS:
                unique = dict(self.samples[sensor])
                series[sensor] = sorted(unique.items())
            end = min(series[s][-1][0] for s in SENSORS)
            if self.last_common_end is None or end > self.last_common_end:
                self.last_received = time.monotonic()
                self.last_common_end = end
            start = end - (WINDOW - 1) * PERIOD_NS
            if self.last_end is not None and end - self.last_end < STRIDE_NS:
                return
            grid = start + np.arange(WINDOW, dtype=np.int64) * PERIOD_NS
            aligned = {}
            for sensor in SENSORS:
                times = np.array([p[0] for p in series[sensor]], dtype=np.int64)
                values = np.array([p[1] for p in series[sensor]], dtype=np.float32)
                if times[0] > start or times[-1] < end:
                    self.note = "Collecting at least 2.56 seconds of motion data."
                    return
                lo = max(0, int(np.searchsorted(times, start)) - 1)
                hi = min(len(times), int(np.searchsorted(times, end, side="right")) + 1)
                if np.any(np.diff(times[lo:hi]) > 250_000_000):
                    self.note = "Sensor data has a gap. Keep streaming for a fresh window."
                    return
                aligned[sensor] = np.column_stack([
                    np.interp(grid - start, times[lo:hi] - start, values[lo:hi, k])
                    for k in range(3)
                ]).astype(np.float32)
            # Sensor Logger uses m/s² and rad/s with standardisation enabled.
            # UCI-HAR accelerations are in g. Its body and total channels are
            # approximated using the iPhone's user acceleration and gravity.
            body = aligned["accelerometer"] / 9.80665
            total = (aligned["accelerometer"] + aligned["gravity"]) / 9.80665
            gyro = aligned["gyroscope"]
            if self.rotation is None:
                # The first window is collected while the user stands still.
                if float(np.sqrt(np.mean(np.sum(aligned["accelerometer"] ** 2, axis=1)))) > 2.5:
                    self.note = "Motion detected. Stand still with the phone upright to calibrate."
                    return
                gravity = aligned["gravity"].mean(axis=0)
                if np.linalg.norm(gravity) < 5:
                    self.note = "Stand still with the phone upright to calibrate."
                    return
                # Start with the upright phone axis convention, then align gravity.
                upright = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]], dtype=float)
                correction = self.align_gravity(upright @ gravity, self.reference)
                self.rotation = correction @ upright
                self.note = "Calibrated. Predictions start with the next window."
                self.last_end = end
                print("Standing calibration complete. You can now move.", flush=True)
                return
            body = body @ self.rotation.T
            gyro = gyro @ self.rotation.T
            total = total @ self.rotation.T
            signals = np.concatenate((body, gyro, total), axis=1)
            normalized = ((signals - self.mean) / self.std).T.astype(np.float32, copy=True)
            with torch.inference_mode():
                probabilities = self.model(torch.from_numpy(normalized).unsqueeze(0)).softmax(1)[0]
            index = int(probabilities.argmax())
            confidence = float(probabilities[index])
            self.result = (self.labels[index].replace("_", " ").title(), confidence)
            self.top = [
                {"label": self.labels[int(i)].replace("_", " ").title(), "probability": float(probabilities[int(i)])}
                for i in torch.argsort(probabilities, descending=True)[:3]
            ]
            self.last_end = end
            self.note = "Live prediction"
            print(f"{self.result[0]}  {confidence:.1%}", flush=True)

    def status(self):
        with self.lock:
            if self.last_received and time.monotonic() - self.last_received > 5:
                return dict(label="Stream paused", confidence=0, detail="Restart or check the iPhone session.", model=self.name)
            if self.result and self.note == "Live prediction":
                return dict(label=self.result[0], confidence=self.result[1], top=self.top,
                            detail=f"Model confidence {self.result[1]:.1%} · updates about every 1.28 s", model=self.name)
        label = "Calibrated" if self.rotation is not None else "Stand still to calibrate"
        return dict(label=label, confidence=0, detail=self.note + " · Keep phone upright and still at your waist for the first 5 seconds.", model=self.name)


def serve(predictor, port):
    class Handler(BaseHTTPRequestHandler):
        def reply(self, code, body, content_type):
            data = body.encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/":
                self.reply(200, PAGE, "text/html; charset=utf-8")
            elif self.path == "/status":
                self.reply(200, json.dumps(predictor.status()), "application/json")
            else:
                self.reply(404, "Not found", "text/plain")

        def do_POST(self):
            if self.path != "/data":
                self.reply(404, "Not found", "text/plain")
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 2_000_000:
                    raise ValueError("Invalid length")
                message = json.loads(self.rfile.read(size))
                predictor.ingest(message)
            except (ValueError, TypeError, json.JSONDecodeError) as exc:
                print("Could not read incoming batch:", exc, flush=True)
                self.reply(400, "Invalid batch", "text/plain")
                return
            self.reply(200, "OK", "text/plain")

        def log_message(self, format, *args):
            pass

    with ThreadingHTTPServer(("0.0.0.0", port), Handler) as server:
        print(f"Dashboard: http://localhost:{port}", flush=True)
        print(f"iPhone push URL: http://YOUR-LAPTOP-WIFI-IP:{port}/data", flush=True)
        print("Press Ctrl+C to stop.", flush=True)
        webbrowser.open(f"http://localhost:{port}")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\nStopped.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", type=Path, default=ROOT / "har_live_bundle.pt")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    if not args.bundle.is_file():
        raise SystemExit("Missing har_live_bundle.pt. Follow the Colab export instructions in README.md.")
    torch.set_num_threads(2)
    serve(Predictor(args.bundle), args.port)
