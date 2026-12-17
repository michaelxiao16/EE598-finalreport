"""Local browser app for hand-coding the ZSC coding samples.

Shows one document at a time with the full label list (and top words) beside it. Clicking a label writes it to
the human_label column of results/<dataset>/zsc/CODING_<role>.xlsx (made by `zsc_pipeline.py sample`). No label
is pre-selected, and ZSC predictions are never read or shown. Each save is atomic, and the app refuses to write
while the sheet is open in Excel, because Excel overwrites the file when it saves.

After coding, `python src/zsc_pipeline.py export-codes <dataset>` copies the codes to
annotations/<dataset>/hand_codes_<role>.csv, which `zsc_pipeline.py evaluate` reads.

Run:  python src/coding_app.py
Open: http://127.0.0.1:8765
"""
import json
import os
import tempfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import openpyxl

RESULTS = Path(__file__).resolve().parent.parent / "results"   # repo root / results; no heavy imports here
SHEETS = {
    "sc_student": ("StudyChat students", RESULTS / "studychat/zsc/CODING_student.xlsx"),
    "sc_tutor": ("StudyChat tutors", RESULTS / "studychat/zsc/CODING_tutor.xlsx"),
    "ed_tutor": ("Education Dialogue tutors", RESULTS / "education_dialogue/zsc/CODING_tutor.xlsx"),
    "ed_student": ("Education Dialogue students", RESULTS / "education_dialogue/zsc/CODING_student.xlsx"),
}
TARGET = 25  # documents to code per sheet


def excel_lock(path):
    return (path.parent / f"~${path.name}").exists()


def load(key):
    path = SHEETS[key][1]
    wb = openpyxl.load_workbook(path)
    ws = wb["code"]
    hdr = [c.value for c in ws[1]]
    docs = []
    for r in ws.iter_rows(min_row=2, values_only=True):
        row = dict(zip(hdr, r))
        docs.append({k: ("" if row.get(k) is None else str(row[k]))
                     for k in ("doc_id", "conversation_id", "text", "human_label", "notes")})
    labels = []
    for r in wb["labels"].iter_rows(min_row=2, values_only=True):
        if r[0] and str(r[0]).strip() != "NONE":
            words = str(r[1] or "").replace("Top words:", "").strip()
            labels.append({"label": str(r[0]).strip(), "words": words})
    return docs, labels


def save(key, doc_id, field, value):
    path = SHEETS[key][1]
    if excel_lock(path):
        raise RuntimeError("This sheet is open in Excel. Close it there first, then try again.")
    wb = openpyxl.load_workbook(path)
    ws = wb["code"]
    hdr = [c.value for c in ws[1]]
    col = hdr.index(field) + 1
    for row in range(2, ws.max_row + 1):
        if str(ws.cell(row, 1).value) == doc_id:
            ws.cell(row, col).value = value or None
            break
    else:
        raise KeyError(doc_id)
    fd, tmp = tempfile.mkstemp(suffix=".xlsx", dir=path.parent)
    os.close(fd)
    wb.save(tmp)
    os.chmod(tmp, 0o644)  # mkstemp makes 0600; keep the sheet's normal permissions
    os.replace(tmp, path)  # atomic, so a crash never leaves a half-written sheet


PAGE = r"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Hand coding</title>
<style>
:root{--ink:#1f2328;--mute:#6b7280;--line:#e5e7eb;--accent:#2563eb;--bg:#f8fafc}
*{box-sizing:border-box}body{margin:0;font:15px/1.5 -apple-system,system-ui,sans-serif;color:var(--ink);background:var(--bg);height:100vh;display:flex;flex-direction:column}
header{display:flex;gap:12px;align-items:center;padding:10px 16px;border-bottom:1px solid var(--line);background:#fff;flex-wrap:wrap}
select,button,input,textarea{font:inherit}
.prog{color:var(--mute)}.warn{color:#b45309;font-weight:600}
main{flex:1;display:grid;grid-template-columns:1.25fr 1fr;min-height:0}
#left{display:flex;flex-direction:column;min-height:0;border-right:1px solid var(--line)}
#meta{padding:10px 16px;display:flex;gap:10px;align-items:center;border-bottom:1px solid var(--line);background:#fff}
#text{flex:1;overflow:auto;padding:16px 20px;white-space:pre-wrap;background:#fff}
#noteBox{padding:10px 16px;border-top:1px solid var(--line);background:#fff}
#noteBox textarea{width:100%;height:56px;border:1px solid var(--line);border-radius:6px;padding:6px}
#right{display:flex;flex-direction:column;min-height:0}
#tools{padding:10px 12px;display:flex;gap:8px;border-bottom:1px solid var(--line);background:#fff}
#q{flex:1;padding:6px 10px;border:1px solid var(--line);border-radius:6px}
#labels{flex:1;overflow:auto;padding:8px 12px}
.lab{display:block;width:100%;text-align:left;border:1px solid var(--line);background:#fff;border-radius:8px;padding:7px 10px;margin:0 0 6px;cursor:pointer}
.lab:hover{border-color:var(--accent)}.lab b{display:block;font-weight:600}
.lab span{color:var(--mute);font-size:13px}.lab kbd{float:right;color:var(--mute);font-size:12px}
.lab.on{background:#dbeafe;border-color:var(--accent)}
.none{border-style:dashed}
.chip{display:inline-block;padding:2px 8px;border-radius:999px;background:#eef2ff;font-size:13px}
.chip.empty{background:#f3f4f6;color:var(--mute)}
.over{opacity:.55}
</style></head><body>
<header>
  <select id="sheet"></select>
  <span class="prog" id="prog"></span>
  <span class="warn" id="msg"></span>
  <span style="margin-left:auto" class="prog">← → move · type to search · Enter picks the top match · Esc clears search</span>
</header>
<main>
  <section id="left">
    <div id="meta"><button id="prev">←</button><strong id="pos"></strong><button id="next">→</button>
      <button id="jump" title="Next document without a code">Next uncoded</button>
      <span id="current" class="chip empty"></span><span class="prog" id="ids"></span></div>
    <div id="text"></div>
    <div id="noteBox"><textarea id="notes" placeholder="Notes (saved when you click away)"></textarea></div>
  </section>
  <section id="right">
    <div id="tools"><input id="q" placeholder="Search labels or top words"><select id="sort"><option value="sheet">Sheet order</option><option value="az">A to Z</option></select></div>
    <div id="labels"></div>
  </section>
</main>
<script>
const TARGET=__TARGET__;let S={key:null,docs:[],labels:[],i:0};
const $=id=>document.getElementById(id);
async function api(path,body){const r=await fetch(path,body?{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)}:{});const j=await r.json();if(!r.ok)throw new Error(j.error||r.statusText);return j}
async function init(){const sheets=await api('/sheets');$('sheet').innerHTML=sheets.map(s=>`<option value="${s.key}">${s.name} (${s.coded}/${TARGET})</option>`).join('');$('sheet').onchange=()=>open($('sheet').value);open(sheets[0].key)}
async function open(key){const d=await api('/load?sheet='+key);S={key,docs:d.docs,labels:d.labels,i:0};$('msg').textContent=d.locked?'Open in Excel: close it there before coding here.':'';const first=S.docs.findIndex((x,i)=>i<TARGET&&!x.human_label);S.i=first<0?0:first;show()}
function coded(){return S.docs.slice(0,TARGET).filter(d=>d.human_label).length}
function show(){const d=S.docs[S.i];$('pos').textContent=`${S.i+1} / ${S.docs.length}`;$('ids').textContent=`${d.doc_id}`;
 $('text').textContent=d.text||'(no text)';$('text').scrollTop=0;$('notes').value=d.notes;
 $('current').textContent=d.human_label||'not coded';$('current').className='chip'+(d.human_label?'':' empty');
 $('prog').textContent=`${coded()} of first ${TARGET} coded`;$('left').classList.toggle('over',S.i>=TARGET);
 const o=$('sheet').selectedOptions[0];if(o)o.textContent=o.textContent.replace(/\(\d+\/\d+\)/,`(${coded()}/${TARGET})`);
 renderLabels()}
function renderLabels(){const q=$('q').value.toLowerCase().trim(),cur=S.docs[S.i].human_label;
 let L=S.labels.map((l,n)=>({...l,n}));if($('sort').value==='az')L.sort((a,b)=>a.label.localeCompare(b.label));
 if(q)L=L.filter(l=>(l.label+' '+l.words).toLowerCase().includes(q));
 const small=S.labels.length<=9;
 $('labels').innerHTML=L.map(l=>`<button class="lab${l.label===cur?' on':''}" data-l="${encodeURIComponent(l.label)}">${small?`<kbd>${l.n+1}</kbd>`:''}<b>${l.label}</b><span>${l.words}</span></button>`).join('')
  +`<button class="lab none${cur==='NONE'?' on':''}" data-l="NONE">${small?'<kbd>0</kbd>':''}<b>NONE</b><span>No label fits</span></button>`;
 document.querySelectorAll('.lab').forEach(b=>b.onclick=()=>pick(decodeURIComponent(b.dataset.l)))}
async function pick(label){const d=S.docs[S.i];const v=d.human_label===label?'':label;
 try{await api('/save',{sheet:S.key,doc_id:d.doc_id,field:'human_label',value:v});d.human_label=v;$('msg').textContent='';
  $('q').value='';if(v&&S.i<S.docs.length-1)S.i++;show()}catch(e){$('msg').textContent=e.message}}
async function saveNotes(){const d=S.docs[S.i],v=$('notes').value;if(v===d.notes)return;
 try{await api('/save',{sheet:S.key,doc_id:d.doc_id,field:'notes',value:v});d.notes=v}catch(e){$('msg').textContent=e.message}}
async function go(n){await saveNotes();S.i=Math.max(0,Math.min(S.docs.length-1,n));$('q').value='';show()}
$('prev').onclick=()=>go(S.i-1);$('next').onclick=()=>go(S.i+1);
$('jump').onclick=()=>{const j=S.docs.findIndex((x,i)=>i>S.i&&!x.human_label);if(j>=0)go(j)};
$('notes').onblur=saveNotes;$('q').oninput=renderLabels;$('sort').onchange=renderLabels;
document.addEventListener('keydown',e=>{if(e.target.id==='notes')return;
 if(e.key==='ArrowRight'&&e.target.id!=='q'){go(S.i+1);return}if(e.key==='ArrowLeft'&&e.target.id!=='q'){go(S.i-1);return}
 if(e.key==='Escape'){$('q').value='';renderLabels();$('q').blur();return}
 if(e.key==='Enter'&&e.target.id==='q'){const b=document.querySelector('.lab');if(b)b.click();return}
 if(e.target.id!=='q'&&S.labels.length<=9&&/^[0-9]$/.test(e.key)){const n=+e.key;if(n===0)pick('NONE');else if(S.labels[n-1])pick(S.labels[n-1].label);return}
 if(e.target.id!=='q'&&e.key.length===1&&!e.metaKey&&!e.ctrlKey){$('q').focus()}});
init();
</script></body></html>""".replace("__TARGET__", str(TARGET))


class H(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype="application/json"):
        data = body.encode() if isinstance(body, str) else body
        self.send_response(code)
        self.send_header("Content-Type", ctype + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        try:
            if self.path == "/":
                return self._send(200, PAGE, "text/html")
            if self.path == "/sheets":
                out = []
                for k, (name, _) in SHEETS.items():
                    docs, _ = load(k)
                    out.append({"key": k, "name": name, "coded": sum(bool(d["human_label"]) for d in docs[:TARGET])})
                return self._send(200, json.dumps(out))
            if self.path.startswith("/load?sheet="):
                key = self.path.split("=", 1)[1]
                docs, labels = load(key)
                return self._send(200, json.dumps({"docs": docs, "labels": labels,
                                                   "locked": excel_lock(SHEETS[key][1])}))
            self._send(404, json.dumps({"error": "not found"}))
        except Exception as e:  # noqa: BLE001
            self._send(500, json.dumps({"error": str(e)}))

    def do_POST(self):
        try:
            b = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if b["field"] not in ("human_label", "notes") or b["sheet"] not in SHEETS:
                raise ValueError("bad request")
            save(b["sheet"], b["doc_id"], b["field"], b["value"])
            self._send(200, json.dumps({"ok": True}))
        except Exception as e:  # noqa: BLE001
            self._send(409, json.dumps({"error": str(e)}))

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    print("Hand-coding app: http://127.0.0.1:8765  (Ctrl+C to stop)", flush=True)
    ThreadingHTTPServer(("127.0.0.1", 8765), H).serve_forever()
