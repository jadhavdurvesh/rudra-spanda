"""SPANDA-only phone camera receiver. Reuses Robot Vision's browser/WebSocket protocol.
Does NOT import or run Robot Vision, mapping, navigation, or 3D visualization.
"""
from __future__ import annotations
import argparse, asyncio, ipaddress, json, socket, ssl, tempfile, time, threading, traceback
from datetime import datetime, timedelta
from pathlib import Path
import cv2, numpy as np
from aiohttp import web
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import NameOID
from rudra_spanda.app import SpandaProcessor

ROOT=Path(__file__).resolve().parent
PHONE_PAGE=ROOT/"phone_camera.html"

def local_ip():
    s=socket.socket(socket.AF_INET,socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8",80)); return s.getsockname()[0]
    except OSError: return "127.0.0.1"
    finally: s.close()

def make_certificate(ip):
    cert_dir=Path(tempfile.gettempdir())/"rudra-spanda-certs"/ip.replace(":","_")
    cert_dir.mkdir(parents=True,exist_ok=True)
    cert_path,key_path=cert_dir/"cert.pem",cert_dir/"key.pem"
    if cert_path.exists() and key_path.exists(): return str(cert_path),str(key_path)
    key=rsa.generate_private_key(public_exponent=65537,key_size=2048)
    now=datetime.utcnow()
    name=x509.Name([x509.NameAttribute(NameOID.COMMON_NAME,ip)])
    cert=(x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(key.public_key())
          .serial_number(x509.random_serial_number()).not_valid_before(now)
          .not_valid_after(now+timedelta(days=30))
          .add_extension(x509.SubjectAlternativeName([x509.IPAddress(ipaddress.ip_address(ip))]),critical=False)
          .sign(key,hashes.SHA256()))
    key_path.write_bytes(key.private_bytes(serialization.Encoding.PEM,serialization.PrivateFormat.TraditionalOpenSSL,serialization.NoEncryption()))
    cert_path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    return str(cert_path),str(key_path)

class State:
    def __init__(self,processor):
        self.processor=processor; self.lock=threading.Lock()
        self.latest_frame=None; self.latest_jpeg=None; self.received=0; self.processed=0
        self.last_error=None; self.last_frame_time=None; self.running=True
    def put(self,frame,arrival):
        rendered=self.processor.process(frame,arrival)
        ok,buf=cv2.imencode(".jpg",rendered,[cv2.IMWRITE_JPEG_QUALITY,75])
        with self.lock:
            self.latest_frame=rendered
            self.latest_jpeg=buf.tobytes() if ok else None
            self.processed+=1; self.last_frame_time=time.time(); self.last_error=None
    def snapshot(self):
        with self.lock:
            return {"ok":True,"service":"rudra-spanda-phone-camera","frames_received":self.received,
                    "frames_processed":self.processed,"available":self.latest_jpeg is not None,
                    "last_error":self.last_error,"last_frame_time":self.last_frame_time,
                    "assessment":self.processor.last_assessment}
    def close(self):
        self.running=False
        self.processor.close()

async def index(_): return web.FileResponse(PHONE_PAGE)
async def health(req): return web.json_response(req.app["state"].snapshot())
async def status(req): return web.json_response(req.app["state"].snapshot())
async def frame_jpg(req):
    with req.app["state"].lock: data=req.app["state"].latest_jpeg
    if data is None: return web.json_response({"available":False},status=503)
    return web.Response(body=data,content_type="image/jpeg",headers={"Cache-Control":"no-store"})
async def monitor(_):
    return web.Response(text="""<!doctype html><html><head><meta name=viewport content='width=device-width,initial-scale=1'><title>RUDRA SPANDA Monitor</title><style>body{background:#0b1017;color:#e9f0f7;font:16px system-ui;margin:24px}img{max-width:100%;background:#000;border-radius:12px}pre{white-space:pre-wrap;background:#151e29;padding:14px;border-radius:10px}</style></head><body><h1>RUDRA SPANDA</h1><p id=s>Waiting for phone camera…</p><img id=f><h2>Assessment telemetry</h2><pre id=j>Waiting…</pre><script>async function u(){try{let r=await fetch('/status');let d=await r.json();s.textContent='Received '+d.frames_received+' · processed '+d.frames_processed;if(d.available)f.src='/frame.jpg?t='+Date.now();j.textContent=JSON.stringify(d.assessment,null,2)||'Waiting for a person / measurements';}catch(e){s.textContent='Disconnected'}}setInterval(u,500);u()</script></body></html>""",content_type="text/html")
async def websocket(req):
    ws=web.WebSocketResponse(max_msg_size=8*1024*1024); await ws.prepare(req)
    state=req.app["state"]; q=asyncio.Queue(maxsize=1)
    print(f"[SPANDA PHONE] connected: {req.remote}",flush=True)
    async def worker():
        while not ws.closed:
            arrival,data=await q.get()
            try:
                arr=np.frombuffer(data,dtype=np.uint8); frame=cv2.imdecode(arr,cv2.IMREAD_COLOR)
                if frame is None: continue
                await asyncio.to_thread(state.put,frame,arrival)
                if state.processed<=3 or state.processed%30==0:
                    print(f"[SPANDA] processed={state.processed} received={state.received}",flush=True)
            except Exception as exc:
                state.last_error=str(exc); print(f"[SPANDA] frame error: {exc}",flush=True); traceback.print_exc()
    task=asyncio.create_task(worker())
    try:
        async for msg in ws:
            if msg.type==web.WSMsgType.BINARY:
                state.received+=1
                if q.full():
                    try:q.get_nowait()
                    except asyncio.QueueEmpty:pass
                try:q.put_nowait((time.monotonic(),bytes(msg.data)))
                except asyncio.QueueFull:pass
            elif msg.type==web.WSMsgType.TEXT:
                await ws.send_str("ACK")
            elif msg.type in (web.WSMsgType.CLOSE,web.WSMsgType.ERROR): break
    finally:
        task.cancel()
        try: await task
        except asyncio.CancelledError: pass
    print("[SPANDA PHONE] disconnected",flush=True)
    return ws

async def main_async(args,state,ip,context):
    app=web.Application(client_max_size=8*1024*1024); app["state"]=state
    app.router.add_get("/",index); app.router.add_get("/ws",websocket); app.router.add_get("/health",health)
    mon=web.Application(); mon["state"]=state
    mon.router.add_get("/",monitor); mon.router.add_get("/status",status); mon.router.add_get("/health",health); mon.router.add_get("/frame.jpg",frame_jpg)
    mr=web.AppRunner(mon); await mr.setup(); await web.TCPSite(mr,"0.0.0.0",args.monitor_port).start()
    runner=web.AppRunner(app); await runner.setup(); await web.TCPSite(runner,"0.0.0.0",args.port,ssl_context=context).start()
    print("\\nRUDRA SPANDA wireless camera session",flush=True)
    print(f"Phone URL: https://{ip}:{args.port}/",flush=True)
    print("Open on phone, accept local certificate warning, tap START CAMERA.",flush=True)
    print(f"SPANDA monitor: http://{ip}:{args.monitor_port}/",flush=True)
    print("Press Ctrl+C here to stop. This server runs SPANDA only; no Vision/map/3D modules.",flush=True)
    try: await asyncio.Event().wait()
    finally:
        await runner.cleanup(); await mr.cleanup()

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--port",type=int,default=8443); p.add_argument("--monitor-port",type=int,default=8080)
    p.add_argument("--mode",choices=("rgb","nir"),default="rgb")
    p.add_argument("--jsonl",default="runs/spanda_assessments.jsonl")
    p.add_argument("--no-pose",action="store_true")
    args=p.parse_args()
    processor=SpandaProcessor(args.mode,args.jsonl,not args.no_pose)
    state=State(processor); ip=local_ip(); cert,key=make_certificate(ip)
    context=ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER); context.load_cert_chain(cert,key)
    try: asyncio.run(main_async(args,state,ip,context))
    except KeyboardInterrupt: print("\\n[SPANDA] stopping",flush=True)
    finally: state.close()

if __name__=="__main__": main()
