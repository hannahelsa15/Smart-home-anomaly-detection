import csv
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

RESULTS = Path("live_anomaly_results_session.csv")
HOST, PORT, MAX_ROWS = "0.0.0.0", 8001, 250

HTML = r"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Smart Home Edge Anomaly Monitor</title>
<style>
:root{color-scheme:dark;--bg:#0b1220;--panel:#111d30;--line:#263750;--muted:#9aabc2;--text:#edf4ff;--teal:#37d6c0;--red:#ff6b78}
*{box-sizing:border-box}body{margin:0;background:linear-gradient(140deg,#0b1220,#101d31);font:15px system-ui,Segoe UI,sans-serif;color:var(--text)}
main{max-width:1200px;margin:auto;padding:28px 20px 50px}.top{display:flex;justify-content:space-between;gap:16px;align-items:center;flex-wrap:wrap}
h1{font-size:clamp(23px,4vw,34px);margin:0 0 7px}.sub,.note{color:var(--muted)}.pill{border:1px solid var(--line);border-radius:99px;padding:8px 13px;color:var(--teal);font-size:13px}
.grid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:14px;margin:24px 0}
.card,.panel{background:rgba(17,29,48,.94);border:1px solid var(--line);border-radius:15px;padding:18px}
.k{color:var(--muted);font-size:13px}.v{font-size:29px;font-weight:700;margin-top:7px}.unit{font-size:13px;color:var(--muted);font-weight:400}
.layout{display:grid;grid-template-columns:1.4fr 1fr;gap:14px}.panel h2{font-size:17px;margin:0 0 15px}
table{border-collapse:collapse;width:100%;font-size:13px}th,td{text-align:left;padding:10px 8px;border-bottom:1px solid #263750;white-space:nowrap}th{color:var(--muted)}
.table-wrap,.alerts{overflow:auto}.bar{height:10px;background:#25364d;border-radius:99px;overflow:hidden;margin:12px 0}.bar span{display:block;height:100%;background:var(--teal);width:0}
.tag{padding:4px 8px;border-radius:99px;font-size:11px;font-weight:700}.normal{background:#123c3a;color:#75e4d3}.anomaly{background:#49242d;color:#ff9ca5}
.note{font-size:13px;line-height:1.5}.empty{padding:25px;text-align:center;color:var(--muted)}
@media(max-width:800px){.grid{grid-template-columns:repeat(2,minmax(0,1fr))}.layout{grid-template-columns:1fr}}
</style></head><body><main>
<div class="top"><div><h1>Smart Home Network Security</h1><p class="sub">Local edge monitoring · Packet-derived flows · Isolation Forest</p></div><div class="pill" id="status">Connecting…</div></div>
<section class="grid">
<div class="card"><div class="k">Flows evaluated</div><div class="v" id="total">0</div></div>
<div class="card"><div class="k">Normal flows</div><div class="v" id="normal">0</div></div>
<div class="card"><div class="k">Anomalies flagged</div><div class="v" id="anomaly">0</div></div>
<div class="card"><div class="k">Average inference</div><div class="v"><span id="latency">—</span><span class="unit"> ms</span></div></div>
</section>
<section class="layout">
<div class="panel"><h2>Recent evaluated flows</h2><div class="table-wrap"><table><thead><tr><th>Time</th><th>Source</th><th>Destination</th><th>Protocol</th><th>Result</th><th>Score</th><th>ms</th></tr></thead><tbody id="flows"><tr><td colspan="7" class="empty">Waiting for flow results…</td></tr></tbody></table></div></div>
<div class="panel"><h2>Detection overview</h2><div class="k">Flagged proportion in recent evaluated results</div><div class="v" id="rate">0%</div><div class="bar"><span id="ratebar"></span></div><p class="note" id="threshold">Waiting for model output.</p><hr style="border:0;border-top:1px solid #263750;margin:18px 0"><h2>Observed protocols</h2><div id="protocols" class="note">No flows yet.</div><p class="note" id="excluded" style="margin-top:18px">Dashboard requests excluded: 0</p><p class="note" id="invalid">Invalid records: 0</p><p class="note">Dashboard's own HTTP requests are retained in packet capture but excluded from model scoring. Processing stays on this Raspberry Pi / local network. An anomaly flag is not proof of a cyberattack.</p></div>
</section>
<div class="panel alerts" style="margin-top:14px"><h2>Latest anomaly flags</h2><div id="alerts" class="note">No anomalies flagged yet.</div></div>
<p class="note">Auto-refresh: 2 seconds · Provisional home-traffic threshold · Read-only dashboard</p>
</main><script>
const el=id=>document.getElementById(id);
function esc(s){return String(s??"").replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));}
function tm(s){return s?esc(s.length>19?s.slice(11,19):s):"—";}
async function update(){try{
const r=await fetch("/api/data",{cache:"no-store"});if(!r.ok)throw Error("API unavailable");const d=await r.json(),a=d.rows||[];
const flagged=d.anomaly_total||0,normal=d.normal_total||0;const recentFlagged=a.filter(x=>x.prediction==="ANOMALY").length;
el("status").textContent=d.file_exists?"LIVE · local":"WAITING FOR RESULTS";
el("total").textContent=d.total_evaluated||0;el("normal").textContent=normal;el("anomaly").textContent=flagged;
el("latency").textContent=a.length?(a.reduce((s,x)=>s+(Number(x.inference_ms)||0),0)/a.length).toFixed(2):"—";
const pct=a.length?recentFlagged/a.length*100:0;el("rate").textContent=pct.toFixed(1)+"%";el("ratebar").style.width=pct+"%";
el("threshold").textContent=d.threshold?"Provisional threshold: "+d.threshold+" · Latest score: "+(a.length?a[a.length-1].anomaly_score:"—"):"Threshold appears after first prediction.";
const p={};a.forEach(x=>p[x.protocol||"Unknown"]=(p[x.protocol||"Unknown"]||0)+1);
el("protocols").innerHTML=Object.entries(p).map(([k,v])=>`<div style="display:flex;justify-content:space-between;padding:5px 0"><span>${esc(k)}</span><b>${v}</b></div>`).join("")||"No flows yet.";
el("excluded").textContent="Dashboard requests excluded from scoring: "+(d.excluded_total||0);el("invalid").textContent="Invalid records (not classified as normal): "+(d.invalid_total||0);
el("flows").innerHTML=a.slice(-30).reverse().map(x=>`<tr><td>${tm(x.timestamp)}</td><td>${esc(x.src_ip)}</td><td>${esc(x.dst_ip)}</td><td>${esc(x.protocol)}</td><td><span class="tag ${x.prediction==="ANOMALY"?"anomaly":"normal"}">${esc(x.prediction)}</span></td><td>${Number(x.anomaly_score).toFixed(4)}</td><td>${Number(x.inference_ms).toFixed(2)}</td></tr>`).join("")||'<tr><td colspan="7" class="empty">Waiting for flow results…</td></tr>';
const alerts=a.filter(x=>x.prediction==="ANOMALY").slice(-12).reverse();
el("alerts").innerHTML=alerts.map(x=>`<div style="padding:9px 0;border-bottom:1px solid #263750"><b style="color:var(--red)">ANOMALY FLAGGED</b> · ${tm(x.timestamp)} · ${esc(x.src_ip)} → ${esc(x.dst_ip)} · ${esc(x.protocol)} · score ${Number(x.anomaly_score).toFixed(4)}</div>`).join("")||"No anomalies flagged in displayed results.";
}catch(e){el("status").textContent="WAITING · "+e.message;}}
update();setInterval(update,2000);
</script></body></html>"""

def get_data():
    empty = {
        "file_exists": RESULTS.exists(),
        "total_evaluated": 0,
        "normal_total": 0,
        "anomaly_total": 0,
        "excluded_total": 0,
        "invalid_total": 0,
        "rows": [],
        "threshold": None
    }

    if not RESULTS.exists():
        return empty

    try:
        with RESULTS.open(newline="", encoding="utf-8") as f:
            all_rows = list(csv.DictReader(f))

        evaluated = [
            r for r in all_rows
            if r.get("prediction") in ("NORMAL", "ANOMALY")
        ]
        excluded_total = sum(
            1 for r in all_rows if r.get("prediction") == "EXCLUDED"
        )
        invalid_total = sum(
            1 for r in all_rows if r.get("prediction") == "INVALID"
        )
        recent = evaluated[-MAX_ROWS:]

        return {
            "file_exists": True,
            "total_evaluated": len(evaluated),
            "normal_total": sum(1 for r in evaluated if r.get("prediction") == "NORMAL"),
            "anomaly_total": sum(1 for r in evaluated if r.get("prediction") == "ANOMALY"),
            "excluded_total": excluded_total,
            "invalid_total": invalid_total,
            "rows": recent,
            "threshold": recent[-1].get("threshold") if recent else None
        }

    except (OSError, csv.Error):
        return empty

class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/":
            body, content_type = HTML.encode(), "text/html; charset=utf-8"
            self.send_response(200)
        elif path == "/api/data":
            body, content_type = json.dumps(get_data()).encode(), "application/json; charset=utf-8"
            self.send_response(200)
        else:
            body, content_type = b"Not found", "text/plain"
            self.send_response(404)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)
    def log_message(self, fmt, *args):
        pass

if __name__ == "__main__":
    print(f"Dashboard listening on port {PORT}. Open http://<PI_IP>:{PORT}", flush=True)
    ThreadingHTTPServer((HOST, PORT), Handler).serve_forever()
