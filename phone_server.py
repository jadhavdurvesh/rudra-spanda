"""SPANDA-only phone camera receiver. No Robot Vision mapping or 3D imports."""
from __future__ import annotations
import argparse, asyncio, ipaddress, socket, ssl, tempfile, time, threading, traceback
from collections import deque
from datetime import datetime, timedelta
from pathlib import Path
import cv2, numpy as np
from aiohttp import web
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import NameOID
from rudra_spanda.app import SpandaProcessor

ROOT = Path(__file__).resolve().parent
PHONE_PAGE = ROOT / "phone_camera.html"

def local_ip():
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.connect(("8.8.8.8", 80)); return sock.getsockname()[0]
    except OSError: return "127.0.0.1"
    finally: sock.close()

def make_certificate(ip):
    cert_dir = Path(tempfile.gettempdir()) / "rudra-spanda-certs" / ip.replace(":", "_")
    cert_dir.mkdir(parents=True, exist_ok=True)
    cert_path, key_path = cert_dir / "cert.pem", cert_dir / "key.pem"
    if cert_path.exists() and key_path.exists(): return str(cert_path), str(key_path)
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    now = datetime.utcnow()
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, ip)])
    cert = (x509.CertificateBuilder().subject_name(name).issuer_name(name)
        .public_key(key.public_key()).serial_number(x509.random_serial_number())
        .not_valid_before(now).not_valid_after(now + timedelta(days=30))
        .add_extension(x509.SubjectAlternativeName([x509.IPAddress(ipaddress.ip_address(ip))]), critical=False)
        .sign(key, hashes.SHA256()))
    key_path.write_bytes(key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.TraditionalOpenSSL, serialization.NoEncryption()))
    cert_path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    return str(cert_path), str(key_path)

class State:
    def __init__(self, processor):
        self.processor = processor
        self.lock = threading.Lock()
        self.latest_jpeg = None
        self.received = 0
        self.processed = 0
        self.dropped = 0
        self.last_error = None
        self.last_frame_time = None
        self.receive_times = deque(maxlen=90)
        self.process_times = deque(maxlen=90)

    def note_received(self, timestamp):
        with self.lock:
            self.received += 1
            self.receive_times.append(timestamp)

    def put(self, frame, arrival):
        rendered = self.processor.process(frame, arrival)
        ok, buf = cv2.imencode(".jpg", rendered, [cv2.IMWRITE_JPEG_QUALITY, 72])
        with self.lock:
            self.latest_jpeg = buf.tobytes() if ok else None
            self.processed += 1
            self.process_times.append(time.monotonic())
            self.last_frame_time = time.time()
            self.last_error = None

    @staticmethod
    def _fps(times):
        if len(times) < 2: return 0.0
        span = times[-1] - times[0]
        return round((len(times) - 1) / span, 1) if span > 0 else 0.0

    def snapshot(self):
        with self.lock:
            return {
                "ok": True, "service": "rudra-spanda-phone-camera",
                "frames_received": self.received, "frames_processed": self.processed,
                "frames_dropped": self.dropped,
                "receive_fps": self._fps(self.receive_times),
                "process_fps": self._fps(self.process_times),
                "available": self.latest_jpeg is not None,
                "last_error": self.last_error, "last_frame_time": self.last_frame_time,
                "assessment": self.processor.last_assessment,
            }

async def index(_): return web.FileResponse(PHONE_PAGE)
async def status(req): return web.json_response(req.app["state"].snapshot())
async def frame_jpg(req):
    with req.app["state"].lock: data = req.app["state"].latest_jpeg
    if data is None: return web.json_response({"available": False}, status=503)
    return web.Response(body=data, content_type="image/jpeg", headers={"Cache-Control": "no-store"})

async def monitor(_):
    page = r"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>RUDRA SPANDA | Live Monitor</title><style>
:root{color-scheme:dark}*{box-sizing:border-box}body{margin:0;background:#080d13;color:#edf4fa;font:15px system-ui,sans-serif}
main{max-width:1180px;margin:auto;padding:24px}.top{display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap}
h1{font-size:26px;margin:0}.muted{color:#91a0ae}.pill{border:1px solid #344252;border-radius:99px;padding:6px 11px;font-size:12px}
.grid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px;margin:20px 0}
.card{background:#121c27;border:1px solid #243344;border-radius:15px;padding:17px;min-width:0}
.k{font-size:12px;color:#9cabb9;text-transform:uppercase;letter-spacing:.08em}.value{font-size:34px;font-weight:750;line-height:1.2;margin:8px 0}.sub{font-size:12px;color:#9cabb9}
.layout{display:grid;grid-template-columns:minmax(0,1.3fr) minmax(280px,.7fr);gap:14px}
img{width:100%;display:block;border-radius:12px;background:#000;min-height:180px;object-fit:contain}
pre{white-space:pre-wrap;overflow-wrap:anywhere;font-size:12px;color:#c4d1dc}
.good{color:#54df9b}.warn{color:#f2c66d}.bad{color:#ff8b8b}
@media(max-width:760px){main{padding:14px}.grid{grid-template-columns:repeat(2,minmax(0,1fr))}.layout{grid-template-columns:1fr}.value{font-size:29px}}
</style></head><body><main>
<div class="top"><div><h1>RUDRA SPANDA</h1><div class="muted">Live physiological and posture research monitor</div></div><div class="pill" id="connection">WAITING FOR CAMERA</div></div>
<section class="grid">
<div class="card"><div class="k">Estimated pulse</div><div class="value" id="bpm">--</div><div class="sub" id="hrstate">Waiting for face samples</div></div>
<div class="card"><div class="k">Signal quality</div><div class="value" id="quality">--</div><div class="sub" id="sampling">Sample rate: -- Hz</div></div>
<div class="card"><div class="k">Posture</div><div class="value" style="font-size:23px" id="posture">UNKNOWN</div><div class="sub" id="fall">Fall event: false</div></div>
<div class="card"><div class="k">Camera throughput</div><div class="value" id="fps">--</div><div class="sub" id="counts">Received 0 · processed 0</div></div>
</section>
<div class="layout"><section class="card"><div class="k">Processed camera frame</div><div style="height:10px"></div><img id="frame" alt="Processed phone camera frame"><p class="sub">Keep the phone steady, face evenly lit, and face plus upper torso in view.</p></section>
<section class="card"><div class="k">Assessment details</div><pre id="details">Waiting for camera data…</pre><div class="sub">Experimental estimates only. Not a medical device or a life/death assessment.</div></section></div>
</main><script>
const $=id=>document.getElementById(id);let lastImage=0;
async function refresh(){try{const res=await fetch('/status',{cache:'no-store'});const d=await res.json();const a=d.assessment||{};const h=a.heart_rate||{};const hd=h.details||{};
$('connection').textContent=d.available?'CAMERA CONNECTED':'WAITING FOR CAMERA';$('connection').className='pill '+(d.available?'good':'warn');
$('bpm').textContent=h.value==null?'--':Number(h.value).toFixed(0)+' bpm';
$('hrstate').textContent=(h.status||'NO DATA')+' · '+(h.method||'');
$('quality').textContent=h.quality||'--';
$('sampling').textContent='Face samples '+(hd.face_samples??'--')+' · '+(hd.sample_rate_hz??hd.face_sample_rate_hz??0)+' Hz';
$('posture').textContent=a.posture||'UNKNOWN';$('fall').textContent='Fall event: '+Boolean(a.fall_event);
$('fps').textContent=(d.receive_fps||0)+' / '+(d.process_fps||0);
$('counts').textContent='Received '+d.frames_received+' · processed '+d.frames_processed+' · dropped '+d.frames_dropped;
$('details').textContent=JSON.stringify(a,null,2);
if(d.available&&Date.now()-lastImage>700){$('frame').src='/frame.jpg?t='+Date.now();lastImage=Date.now()}
}catch(e){$('connection').textContent='SERVER DISCONNECTED'}}
refresh();setInterval(refresh,500);
</script></body></html>"""
    return web.Response(text=page, content_type="text/html")

async def websocket(req):
    ws = web.WebSocketResponse(max_msg_size=8 * 1024 * 1024)
    await ws.prepare(req)
    state = req.app["state"]
    queue = asyncio.Queue(maxsize=1)
    print(f"[SPANDA PHONE] connected: {req.remote}", flush=True)
    async def worker():
        while not ws.closed:
            arrival, data = await queue.get()
            try:
                frame = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
                if frame is not None:
                    await asyncio.to_thread(state.put, frame, arrival)
            except Exception as exc:
                state.last_error = str(exc)
                print(f"[SPANDA] frame error: {exc}", flush=True)
                traceback.print_exc()
    task = asyncio.create_task(worker())
    try:
        async for msg in ws:
            if msg.type == web.WSMsgType.BINARY:
                arrival = time.monotonic()
                state.note_received(arrival)
                if queue.full():
                    try:
                        queue.get_nowait()
                        with state.lock: state.dropped += 1
                    except asyncio.QueueEmpty: pass
                try: queue.put_nowait((arrival, bytes(msg.data)))
                except asyncio.QueueFull:
                    with state.lock: state.dropped += 1
            elif msg.type == web.WSMsgType.TEXT:
                await ws.send_str("ACK")
            elif msg.type in (web.WSMsgType.CLOSE, web.WSMsgType.ERROR): break
    finally:
        task.cancel()
        try: await task
        except asyncio.CancelledError: pass
    print("[SPANDA PHONE] disconnected", flush=True)
    return ws

async def main_async(args, state, ip, context):
    app = web.Application(client_max_size=8 * 1024 * 1024); app["state"] = state
    app.router.add_get("/", index); app.router.add_get("/ws", websocket); app.router.add_get("/health", status)
    monitor_app = web.Application(); monitor_app["state"] = state
    monitor_app.router.add_get("/", monitor); monitor_app.router.add_get("/status", status)
    monitor_app.router.add_get("/frame.jpg", frame_jpg); monitor_app.router.add_get("/health", status)
    mr = web.AppRunner(monitor_app); await mr.setup()
    await web.TCPSite(mr, "0.0.0.0", args.monitor_port).start()
    runner = web.AppRunner(app); await runner.setup()
    await web.TCPSite(runner, "0.0.0.0", args.port, ssl_context=context).start()
    print(f"\nRUDRA SPANDA wireless camera session\nPhone URL: https://{ip}:{args.port}/")
    print(f"SPANDA monitor: http://{ip}:{args.monitor_port}/")
    print("SPANDA-only server: no Robot Vision mapping or 3D modules.", flush=True)
    try: await asyncio.Event().wait()
    finally: await runner.cleanup(); await mr.cleanup()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8443)
    parser.add_argument("--monitor-port", type=int, default=8080)
    parser.add_argument("--mode", choices=("rgb", "nir"), default="rgb")
    parser.add_argument("--jsonl", default="runs/spanda_assessments.jsonl")
    parser.add_argument("--no-pose", action="store_true")
    args = parser.parse_args()
    processor = SpandaProcessor(args.mode, args.jsonl, not args.no_pose)
    state = State(processor); ip = local_ip(); cert, key = make_certificate(ip)
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER); context.load_cert_chain(cert, key)
    try: asyncio.run(main_async(args, state, ip, context))
    except KeyboardInterrupt: print("\n[SPANDA] stopping", flush=True)
    finally: state.close()

if __name__ == "__main__": main()
