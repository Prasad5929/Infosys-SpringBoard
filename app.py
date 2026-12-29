import os, re, csv, json, sqlite3, hashlib, time
from pathlib import Path
from datetime import datetime
from flask import Flask, request, jsonify, render_template_string
from werkzeug.utils import secure_filename
try:
    from pypdf import PdfReader
except Exception: PdfReader = None
try:
    from docx import Document as DocxDocument
except Exception: DocxDocument = None
try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
except Exception: TfidfVectorizer = cosine_similarity = None

ROOT=Path(__file__).resolve().parent; UPLOADS=ROOT/'uploads'; UPLOADS.mkdir(exist_ok=True)
DB=ROOT/'knowledge_platform.db'; app=Flask(__name__); app.config['MAX_CONTENT_LENGTH']=20*1024*1024
ALLOWED={'.pdf','.docx','.txt','.csv'}; TOP_K=5; MIN_SCORE=.035; CHUNK_SIZE=850; OVERLAP=100

def connect():
    c=sqlite3.connect(DB); c.row_factory=sqlite3.Row; return c

def stamp(): return datetime.now().isoformat(timespec='seconds')

def init():
    with connect() as c:
        c.executescript('''CREATE TABLE IF NOT EXISTS docs(id INTEGER PRIMARY KEY,filename TEXT,domain TEXT,kind TEXT,created TEXT,hash TEXT UNIQUE);
        CREATE TABLE IF NOT EXISTS chunks(id INTEGER PRIMARY KEY,doc_id INTEGER,idx INTEGER,body TEXT);
        CREATE TABLE IF NOT EXISTS turns(id INTEGER PRIMARY KEY,session TEXT,query TEXT,answer TEXT,domain TEXT,qtype TEXT,confidence REAL,status TEXT,clarify INTEGER,sources TEXT,created TEXT);
        CREATE TABLE IF NOT EXISTS events(id INTEGER PRIMARY KEY,turn_id INTEGER,event TEXT,details TEXT,created TEXT);''')
    seed()

def chunk_text(text):
    text=re.sub(r'\s+',' ',text).strip(); out=[]; start=0
    while start<len(text):
        end=min(len(text),start+CHUNK_SIZE)
        if end<len(text):
            boundary=text.rfind('. ',start,end)
            if boundary>start+CHUNK_SIZE//2: end=boundary+1
        part=text[start:end].strip()
        if part: out.append(part)
        if end>=len(text): break
        start=max(start+1,end-OVERLAP)
    return out

def add_doc(name,domain,kind,text):
    pieces=chunk_text(text)
    if not pieces: raise ValueError('No readable text was extracted.')
    digest=hashlib.sha256(text.encode('utf8','ignore')).hexdigest()
    with connect() as c:
        old=c.execute('SELECT id FROM docs WHERE hash=?',(digest,)).fetchone()
        if old: return old['id'],0,True
        cur=c.execute('INSERT INTO docs(filename,domain,kind,created,hash) VALUES(?,?,?,?,?)',(name,domain,kind,stamp(),digest)); did=cur.lastrowid
        c.executemany('INSERT INTO chunks(doc_id,idx,body) VALUES(?,?,?)',[(did,i,x) for i,x in enumerate(pieces)])
    return did,len(pieces),False

def seed():
    with connect() as c: n=c.execute('SELECT COUNT(*) FROM docs').fetchone()[0]
    if n: return
    examples=[
    ('AI_RAG_Basics.txt','Artificial Intelligence','''Retrieval-Augmented Generation (RAG) combines information retrieval with language generation. A RAG system searches an external knowledge base for relevant passages and supplies those passages as context to a language model. Document ingestion includes text extraction, cleaning, chunking, embedding generation and vector indexing. Chunk overlap preserves context across chunk boundaries. Retrieval quality can be evaluated using precision at k, recall and human relevance judgements. A reliable response should say when evidence is insufficient instead of inventing facts.'''),
    ('Cybersecurity_Guide.txt','Cybersecurity','''Cybersecurity protects systems, networks and data from unauthorized access, disruption or damage. Strong account security uses unique passwords and multi-factor authentication. Software should be updated regularly to reduce known vulnerabilities. Phishing messages may create urgency, request credentials or contain suspicious links. Verify unexpected requests through a trusted channel. Backups should be maintained and tested. Incident response includes identification, containment, eradication, recovery and documentation.'''),
    ('Study_Skills.txt','Education','''Effective study planning starts by listing topics, deadlines and available study time. Break large topics into smaller learning objectives. Active recall means retrieving information from memory without looking at notes. Spaced repetition revisits material over increasing intervals. Practice questions help identify knowledge gaps. A revision session can include review, focused practice and reflection on mistakes. Progress can be tracked using completed topics, quiz scores and confidence ratings.''')]
    for name,domain,text in examples: add_doc(name,domain,'.txt',text)

def read_file(path,ext):
    if ext=='.txt': return path.read_text(encoding='utf8',errors='ignore')
    if ext=='.csv':
        with path.open(encoding='utf-8-sig',errors='ignore',newline='') as f: return '\n'.join(' | '.join(r) for r in csv.reader(f))
    if ext=='.pdf':
        if not PdfReader: raise ValueError('Install pypdf to read PDF files.')
        return '\n'.join(p.extract_text() or '' for p in PdfReader(str(path)).pages)
    if ext=='.docx':
        if not DocxDocument: raise ValueError('Install python-docx to read DOCX files.')
        return '\n'.join(p.text for p in DocxDocument(str(path)).paragraphs)
    raise ValueError('Unsupported file format.')

def get_chunks(domain='All domains'):
    with connect() as c:
        if domain!='All domains': rows=c.execute('SELECT x.*,d.filename,d.domain FROM chunks x JOIN docs d ON d.id=x.doc_id WHERE d.domain=?',(domain,)).fetchall()
        else: rows=c.execute('SELECT x.*,d.filename,d.domain FROM chunks x JOIN docs d ON d.id=x.doc_id').fetchall()
    return [dict(r) for r in rows]

def retrieve(query,domain):
    rows=get_chunks(domain)
    if not rows: return []
    texts=[x['body'] for x in rows]
    if TfidfVectorizer:
        v=TfidfVectorizer(stop_words='english',ngram_range=(1,2),sublinear_tf=True); m=v.fit_transform(texts+[query]); scores=cosine_similarity(m[-1],m[:-1]).ravel()
    else:
        q=set(re.findall(r'\w+',query.lower())); scores=[]
        for x in rows:
            w=set(re.findall(r'\w+',x['body'].lower())); scores.append(len(q&w)/max(1,len(q)))
    ranked=sorted(zip(scores,rows),key=lambda z:z[0],reverse=True)
    return [{'score':round(float(s),4),**r} for s,r in ranked[:TOP_K] if s>0]

def classify(q):
    s=q.lower().strip()
    if len(s.split())<3: return 'ambiguous',.55
    if any(x in s for x in ('compare','difference','versus',' vs ')): return 'comparative',.9
    if any(x in s for x in ('how to','steps','process','procedure')): return 'procedural',.88
    return 'factual',.85

def answer_from_sources(q,sources):
    if not sources: return 'I could not find sufficient supporting information in this knowledge domain. Please upload a relevant document or refine your question.',0.0
    # Optional grounded Gemini response; local fallback is extractive and does not invent facts.
    key=os.getenv('GEMINI_API_KEY')
    if key:
        try:
            from google import genai
            client=genai.Client(api_key=key)
            evidence='\n'.join(f'[{i+1}] {s["body"]}' for i,s in enumerate(sources))
            prompt=f'Answer ONLY from the evidence. If insufficient, say so. Cite sources [1], [2].\nQuestion: {q}\nEvidence:\n{evidence}'
            result=client.models.generate_content(model=os.getenv('GEMINI_MODEL','gemini-2.5-flash'),contents=prompt)
            if result.text: return result.text.strip(),min(.95,max(.3,sources[0]['score']*1.7+.2))
        except Exception: pass
    words=set(re.findall(r'\w+',q.lower()))-{'what','how','the','and','for','are','is','does','can','you'}
    candidates=[]
    for src in sources:
        for sent in re.split(r'(?<=[.!?])\s+',src['body']):
            overlap=len(words & set(re.findall(r'\w+',sent.lower())))
            if overlap: candidates.append((overlap/max(1,len(words)),sent.strip()))
    candidates.sort(reverse=True); chosen=[]; seen=set()
    for _,s in candidates:
        if s and s.lower() not in seen: chosen.append(s); seen.add(s.lower())
        if len(chosen)==4: break
    text=' '.join(chosen) if chosen else sources[0]['body'][:650]
    return text,round(min(.92,max(.15,sources[0]['score']*1.6+.12)),2)

def memory(session):
    with connect() as c: rows=c.execute('SELECT query,answer FROM turns WHERE session=? ORDER BY id DESC LIMIT 5',(session,)).fetchall()
    return [dict(r) for r in reversed(rows)]

def domains():
    with connect() as c: return [r[0] for r in c.execute('SELECT DISTINCT domain FROM docs ORDER BY domain')]

def analytics_data():
    with connect() as c:
        total=c.execute('SELECT COUNT(*) FROM turns').fetchone()[0]
        unanswered=c.execute("SELECT COUNT(*) FROM turns WHERE status='unanswered'").fetchone()[0]
        low=c.execute('SELECT COUNT(*) FROM turns WHERE confidence<0.45').fetchone()[0]
        clarify=c.execute('SELECT COUNT(*) FROM turns WHERE clarify=1').fetchone()[0]
        gaps=[dict(x) for x in c.execute("SELECT query,COUNT(*) count FROM turns WHERE status='unanswered' OR confidence<0.45 GROUP BY lower(query) ORDER BY count DESC LIMIT 10")]
        qtypes=[dict(x) for x in c.execute('SELECT qtype,COUNT(*) count FROM turns GROUP BY qtype')]
        domain_counts=[dict(x) for x in c.execute('SELECT domain,COUNT(*) count FROM turns GROUP BY domain')]
        recent=[dict(x) for x in c.execute('SELECT query,confidence,status,domain,created FROM turns ORDER BY id DESC LIMIT 20')]
    terms={}
    stop={'what','which','when','where','does','with','from','this','that','about','have','your','please'}
    for r in recent:
        for w in re.findall(r'[a-zA-Z]{4,}',r['query'].lower()):
            if w not in stop: terms[w]=terms.get(w,0)+1
    return dict(total=total,unanswered=unanswered,low_confidence=low,clarifications=clarify,
                gaps=gaps,qtypes=qtypes,domain_counts=domain_counts,common_terms=sorted(terms.items(),key=lambda x:-x[1])[:8],recent=recent)

@app.route('/')
def home(): return render_template_string(HTML)
@app.route('/api/status')
def status():
    with connect() as c: docs=c.execute('SELECT COUNT(*) FROM docs').fetchone()[0]; chunks=c.execute('SELECT COUNT(*) FROM chunks').fetchone()[0]
    return jsonify(documents=docs,chunks=chunks,domains=domains(),retrieval='TF-IDF cosine similarity')
@app.route('/api/upload',methods=['POST'])
def upload():
    f=request.files.get('file'); domain=(request.form.get('domain') or 'General').strip()
    if not f or not f.filename: return jsonify(error='Select a file.'),400
    name=secure_filename(f.filename); ext=Path(name).suffix.lower()
    if ext not in ALLOWED: return jsonify(error='Allowed: PDF, DOCX, TXT, CSV.'),400
    temp=UPLOADS/(str(time.time_ns())+'_'+name); f.save(temp)
    try:
        text=read_file(temp,ext); did,n,dup=add_doc(name,domain,ext,text)
        return jsonify(message='Already indexed' if dup else 'Document indexed',document_id=did,chunks=n)
    except Exception as e: return jsonify(error=str(e)),400
    finally: temp.unlink(missing_ok=True)
@app.route('/api/query',methods=['POST'])
def query():
    data=request.get_json(force=True); q=(data.get('query') or '').strip(); domain=data.get('domain','All domains'); session=data.get('session_id','browser-session')
    if not q: return jsonify(error='Enter a question.'),400
    start=time.perf_counter(); qtype,qconf=classify(q); prior=memory(session); clarification=qtype=='ambiguous'
    retrieval_query=q
    if prior and re.search(r'\b(it|that|those|they|them|this|their|its|what about|how about|why|and then)\b',q.lower()):
        retrieval_query=prior[-1]['query']+' '+q
    if clarification: sources=[]; answer='Could you make your question more specific? Please mention the topic or document you want me to search.'; conf=.2; status='clarification_required'
    else:
        sources=retrieve(retrieval_query,domain); answer,conf=answer_from_sources(q,sources)
        if not sources or sources[0]['score']<MIN_SCORE:
            status='unanswered'; conf=min(conf,.3)
            if sources: answer='I found only weakly related content, so I cannot provide a reliable answer. Please upload a more relevant document or refine your question.'
        else: status='answered'
    elapsed=round((time.perf_counter()-start)*1000,2)
    slim=[dict(filename=s['filename'],domain=s['domain'],chunk_index=s['idx'],score=s['score'],content=s['body'][:900]) for s in sources]
    with connect() as c:
        cur=c.execute('INSERT INTO turns(session,query,answer,domain,qtype,confidence,status,clarify,sources,created) VALUES(?,?,?,?,?,?,?,?,?,?)',
          (session,q,answer,domain,qtype,conf,status,int(clarification),json.dumps(slim),stamp())); tid=cur.lastrowid
        c.execute('INSERT INTO events(turn_id,event,details,created) VALUES(?,?,?,?)',(tid,'query_processed',json.dumps({'latency_ms':elapsed,'sources':len(slim)}),stamp()))
    return jsonify(answer=answer,query_type=qtype,query_confidence=qconf,confidence=conf,status=status,clarification_needed=clarification,
                   sources=slim,memory_turns_used=len(prior),latency_ms=elapsed)
@app.route('/api/analytics')
def analytics(): return jsonify(analytics_data())
@app.route('/api/documents')
def documents():
    with connect() as c: rows=c.execute('SELECT d.filename,d.domain,d.kind,d.created,COUNT(x.id) chunks FROM docs d LEFT JOIN chunks x ON x.doc_id=d.id GROUP BY d.id ORDER BY d.id DESC').fetchall()
    return jsonify([dict(r) for r in rows])
@app.route('/api/demo')
def demo():
    return jsonify(samples=[['Artificial Intelligence','What is retrieval augmented generation and how does it work?'],['Cybersecurity','What are the steps in incident response?'],['Education','How can active recall and spaced repetition help students?'],['All domains','Compare document retrieval and practice questions for finding knowledge gaps.'],['Cybersecurity','What is the secret admin password?']])

HTML=r'''<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>AI Knowledge Retrieval Platform</title><style>
body{margin:0;background:#f3f6fb;color:#182238;font:15px Segoe UI,Arial}header{background:#19315d;color:white;padding:22px max(18px,calc((100% - 1120px)/2))}h1{font-size:23px;margin:0}header p{margin:5px 0;color:#dce6ff}main{max-width:1120px;margin:20px auto;padding:0 15px}.grid{display:grid;grid-template-columns:1fr 1fr;gap:15px}.card{background:white;border:1px solid #dce4ef;border-radius:12px;padding:17px;margin-bottom:15px}h2{font-size:18px;margin:0 0 12px}label{display:block;font-weight:600;margin:9px 0 5px}input,select,textarea{width:100%;padding:10px;border:1px solid #cbd5e1;border-radius:7px;font:inherit;box-sizing:border-box}button{background:#2857c5;color:white;border:0;border-radius:7px;padding:9px 13px;margin:8px 5px 0 0;cursor:pointer}button.alt{background:#e8eef9;color:#22365d}.muted,small{color:#68758a}#answer{background:#f7f9ff;border:1px solid #dce4ef;border-radius:8px;padding:12px;white-space:pre-wrap;min-height:50px}.source{border-top:1px solid #e4e9f1;padding:9px 0}.stats{display:grid;grid-template-columns:repeat(4,1fr);gap:9px}.stat{background:#f6f8fc;border:1px solid #e0e6ef;border-radius:8px;padding:10px}.stat b{display:block;font-size:23px}.tag{display:inline-block;background:#eaf0ff;color:#244c9c;padding:3px 7px;border-radius:20px;margin:3px;font-size:12px}.notice{background:#fff8e7;border:1px solid #efdfa9;padding:10px;border-radius:8px;margin-top:12px}@media(max-width:740px){.grid{grid-template-columns:1fr}.stats{grid-template-columns:1fr 1fr}}
</style></head><body><header><h1>AI-Based Knowledge Retrieval Platform</h1><p>RAG · Multi-Agent Query Resolution · Memory · Voice · Analytics</p></header><main>
<div class="card"><b>System status:</b> <span id="status" class="muted">Loading...</span><br><b>Knowledge domains:</b> <span id="domains" class="muted"></span></div>
<div class="grid"><section class="card"><h2>1. Document ingestion (M1)</h2><label>Knowledge domain</label><input id="domain" value="Artificial Intelligence"><label>Choose PDF, DOCX, TXT or CSV</label><input type="file" id="file" accept=".pdf,.docx,.txt,.csv"><button onclick="upload()">Upload and index</button><div id="uploadMsg" class="muted"></div><h2 style="margin-top:20px">Indexed documents</h2><div id="docs"></div></section>
<section class="card"><h2>2. Ask a question (M2/M3)</h2><label>Search domain</label><select id="searchDomain"><option>All domains</option></select><label>Question</label><textarea id="question" rows="3" placeholder="Ask a question from your documents"></textarea><button onclick="ask()">Ask</button><button class="alt" onclick="voice()">🎙 Voice input</button><button class="alt" onclick="speak()">🔊 Read answer</button><small id="voiceStatus">Voice features work in supported browsers such as Chrome or Edge.</small><h2 style="margin-top:15px">Answer</h2><div id="answer">Your answer appears here.</div><div id="meta" class="muted"></div><h2 style="margin-top:15px">Sources and transparency (M3)</h2><div id="sources" class="muted">No query yet.</div></section></div>
<section class="card"><h2>3. Query analytics and knowledge gaps (M4.1)</h2><div class="stats"><div class="stat"><small>Total queries</small><b id="total">0</b></div><div class="stat"><small>Unanswered</small><b id="unanswered">0</b></div><div class="stat"><small>Low confidence</small><b id="low">0</b></div><div class="stat"><small>Clarifications</small><b id="clarify">0</b></div></div><div class="grid" style="margin-top:12px"><div><b>Common query themes</b><div id="themes" class="muted">No queries yet.</div></div><div><b>Potential knowledge gaps</b><div id="gaps" class="muted">No gaps yet.</div></div></div></section>
<section class="card"><h2>4. End-to-end demo and testing (M4.2–M4.4)</h2><div id="samples"></div><div class="notice">Three sample knowledge domains are loaded automatically on first run. For your final evaluation, also upload your own representative documents in at least three domains and record real test results. Do not claim measured accuracy unless you calculate it from test cases.</div></section></main>
<script>
const $=id=>document.getElementById(id);
const session='web-'+(localStorage.ragSession||(localStorage.ragSession=Date.now()));let last='';
function esc(s){return String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]))}
async function api(url,opt){let r=await fetch(url,opt),d=await r.json();if(!r.ok)throw Error(d.error||'Request failed');return d}
async function refresh(){try{let s=await api('/api/status');$('status').textContent=s.documents+' documents, '+s.chunks+' chunks; retrieval: '+s.retrieval;$('domains').textContent=s.domains.join(', ');let sel=$('searchDomain'),old=sel.value;sel.innerHTML='<option>All domains</option>'+s.domains.map(x=>'<option>'+esc(x)+'</option>').join('');sel.value=s.domains.includes(old)?old:'All domains';let ds=await api('/api/documents');$('docs').innerHTML=ds.map(x=>'<div class="source"><b>'+esc(x.filename)+'</b><br><small>'+esc(x.domain)+' · '+x.chunks+' chunks</small></div>').join('')||'No documents';let a=await api('/api/analytics');$('total').textContent=a.total;$('unanswered').textContent=a.unanswered;$('low').textContent=a.low_confidence;$('clarify').textContent=a.clarifications;$('themes').innerHTML=a.common_terms.map(x=>'<span class="tag">'+esc(x[0])+' ('+x[1]+')</span>').join(' ')||'No queries yet';$('gaps').innerHTML=a.gaps.map(x=>'<div class="source">'+esc(x.query)+' ('+x.count+')</div>').join('')||'No gaps yet'}catch(e){$('status').textContent=e.message}}
async function upload(){let f=$('file').files[0];if(!f){alert('Choose a document.');return}let fd=new FormData();fd.append('file',f);fd.append('domain',$('domain').value);$('uploadMsg').textContent='Uploading and indexing...';try{let d=await api('/api/upload',{method:'POST',body:fd});$('uploadMsg').textContent=d.message+'; '+d.chunks+' chunks created.';refresh()}catch(e){$('uploadMsg').textContent=e.message}}
async function ask(){let q=$('question').value.trim();if(!q)return alert('Enter a question.');$('answer').textContent='Processing...';try{let d=await api('/api/query',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({query:q,domain:$('searchDomain').value,session_id:session})});last=d.answer;$('answer').textContent=d.answer;$('meta').innerHTML='<span class="tag">'+esc(d.query_type)+'</span><span class="tag">Confidence '+Math.round(d.confidence*100)+'%</span><span class="tag">'+esc(d.status)+'</span><span class="tag">'+d.latency_ms+' ms</span><span class="tag">Memory turns '+d.memory_turns_used+'</span>';$('sources').innerHTML=d.sources.map((s,i)=>'<div class="source"><b>['+(i+1)+'] '+esc(s.filename)+'</b> · '+esc(s.domain)+' · chunk '+s.chunk_index+' · score '+s.score+'<p>'+esc(s.content)+'</p></div>').join('')||'No supporting source retrieved.';refresh()}catch(e){$('answer').textContent=e.message}}
function voice(){let SR=window.SpeechRecognition||window.webkitSpeechRecognition;if(!SR){$('voiceStatus').textContent='Speech recognition unavailable in this browser. Try Chrome or Edge.';return}let r=new SR();r.lang='en-IN';r.interimResults=false;$('voiceStatus').textContent='Listening...';r.onresult=e=>{$('question').value=e.results[0][0].transcript;$('voiceStatus').textContent='Speech captured. Press Ask.'};r.onerror=e=>$('voiceStatus').textContent='Voice error: '+e.error;r.start()}
function speak(){if(!last)return alert('No answer to read.');if(!window.speechSynthesis)return alert('Text-to-speech unavailable.');speechSynthesis.cancel();let u=new SpeechSynthesisUtterance(last);u.lang='en-IN';speechSynthesis.speak(u)}
async function samples(){let d=await api('/api/demo');$('samples').innerHTML=d.samples.map(x=>'<div class="source"><b>'+esc(x[0])+'</b><br>'+esc(x[1])+'<br><button class="alt" onclick="runSample('+JSON.stringify(x[1])+','+JSON.stringify(x[0])+')">Run test query</button></div>').join('')}
function runSample(q,d){$('question').value=q;$('searchDomain').value=d;ask()}refresh();samples();
</script></body></html>'''

if __name__=='__main__':
    init(); print('AI Knowledge Retrieval Platform running at http://127.0.0.1:5000'); app.run(host='127.0.0.1',port=5000,debug=True)
