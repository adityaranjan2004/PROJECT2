import json
import math
import random
import time
import threading
import urllib.request
import urllib.error
from http.server import BaseHTTPRequestHandler, HTTPServer
import heapq
import re
from urllib.parse import urlparse, parse_qs

DIMS = 16

# --- DISTANCES ---
def euclidean(a, b):
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))

def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    na = sum(x * x for x in a)
    nb = sum(x * x for x in b)
    if na < 1e-9 or nb < 1e-9: return 1.0
    return 1.0 - dot / (math.sqrt(na) * math.sqrt(nb))

def manhattan(a, b):
    return sum(abs(x - y) for x, y in zip(a, b))

def get_dist_fn(m):
    if m == "cosine": return cosine
    if m == "manhattan": return manhattan
    return euclidean

# --- BRUTE FORCE ---
class BruteForce:
    def __init__(self):
        self.items = []
    
    def insert(self, v):
        self.items.append(v)
    
    def knn(self, q, k, dist_fn):
        r = [(dist_fn(q, v['emb']), v['id']) for v in self.items]
        r.sort(key=lambda x: x[0])
        return r[:k]
        
    def remove(self, id):
        self.items = [v for v in self.items if v['id'] != id]

# --- KD-TREE ---
class KDNode:
    def __init__(self, item):
        self.item = item
        self.left = None
        self.right = None

class KDTree:
    def __init__(self, dims):
        self.root = None
        self.dims = dims
        
    def _ins(self, n, v, d):
        if not n: return KDNode(v)
        ax = d % self.dims
        if v['emb'][ax] < n.item['emb'][ax]:
            n.left = self._ins(n.left, v, d+1)
        else:
            n.right = self._ins(n.right, v, d+1)
        return n
        
    def insert(self, v):
        self.root = self._ins(self.root, v, 0)
        
    def _knn(self, n, q, k, d, dist_fn, heap):
        if not n: return
        dn = dist_fn(q, n.item['emb'])
        # heapq is min-heap, we want max-heap to pop largest distance, so we store -dn
        if len(heap) < k or dn < -heap[0][0]:
            heapq.heappush(heap, (-dn, n.item['id']))
            if len(heap) > k: heapq.heappop(heap)
            
        ax = d % self.dims
        diff = q[ax] - n.item['emb'][ax]
        closer, farther = (n.left, n.right) if diff < 0 else (n.right, n.left)
        
        self._knn(closer, q, k, d+1, dist_fn, heap)
        if len(heap) < k or abs(diff) < -heap[0][0]:
            self._knn(farther, q, k, d+1, dist_fn, heap)

    def knn(self, q, k, dist_fn):
        heap = []
        self._knn(self.root, q, k, 0, dist_fn, heap)
        r = [(-h[0], h[1]) for h in heap]
        r.sort(key=lambda x: x[0])
        return r

    def rebuild(self, items):
        self.root = None
        for v in items:
            self.insert(v)

# --- HNSW ---
class HNSW:
    def __init__(self, m=16, ef_build=200):
        self.M = m
        self.M0 = 2 * m
        self.ef_build = ef_build
        self.mL = 1.0 / math.log(m)
        self.G = {} # id -> {'item': v, 'maxLyr': lvl, 'nbrs': [[] for _ in range(lvl+1)]}
        self.topLayer = -1
        self.entryPt = -1
        
    def randLevel(self):
        return int(-math.log(random.random()) * self.mL)
        
    def searchLayer(self, q, ep, ef, lyr, dist_fn):
        vis = {ep}
        d0 = dist_fn(q, self.G[ep]['item']['emb'])
        cands = [(d0, ep)] # min-heap
        found = [(-d0, ep)] # max-heap
        
        while cands:
            cd, cid = heapq.heappop(cands)
            if len(found) >= ef and cd > -found[0][0]:
                break
            if lyr >= len(self.G[cid]['nbrs']):
                continue
            for nid in self.G[cid]['nbrs'][lyr]:
                if nid in vis or nid not in self.G:
                    continue
                vis.add(nid)
                nd = dist_fn(q, self.G[nid]['item']['emb'])
                if len(found) < ef or nd < -found[0][0]:
                    heapq.heappush(cands, (nd, nid))
                    heapq.heappush(found, (-nd, nid))
                    if len(found) > ef: heapq.heappop(found)
                    
        res = [(-h[0], h[1]) for h in found]
        res.sort(key=lambda x: x[0])
        return res
        
    def selectNbrs(self, cands, maxM):
        return [c[1] for c in cands[:maxM]]
        
    def insert(self, item, dist_fn):
        id = item['id']
        lvl = self.randLevel()
        self.G[id] = {'item': item, 'maxLyr': lvl, 'nbrs': [[] for _ in range(lvl + 1)]}
        
        if self.entryPt == -1:
            self.entryPt = id
            self.topLayer = lvl
            return
            
        ep = self.entryPt
        for lc in range(self.topLayer, lvl, -1):
            if lc < len(self.G[ep]['nbrs']):
                W = self.searchLayer(item['emb'], ep, 1, lc, dist_fn)
                if W: ep = W[0][1]
                
        for lc in range(min(self.topLayer, lvl), -1, -1):
            W = self.searchLayer(item['emb'], ep, self.ef_build, lc, dist_fn)
            maxM = self.M0 if lc == 0 else self.M
            sel = self.selectNbrs(W, maxM)
            self.G[id]['nbrs'][lc] = sel
            
            for nid in sel:
                if nid not in self.G: continue
                if len(self.G[nid]['nbrs']) <= lc:
                    self.G[nid]['nbrs'].extend([[] for _ in range(lc + 1 - len(self.G[nid]['nbrs']))])
                conn = self.G[nid]['nbrs'][lc]
                conn.append(id)
                if len(conn) > maxM:
                    ds = [(dist_fn(self.G[nid]['item']['emb'], self.G[c]['item']['emb']), c) for c in conn if c in self.G]
                    ds.sort(key=lambda x: x[0])
                    self.G[nid]['nbrs'][lc] = [c[1] for c in ds[:maxM]]
            if W: ep = W[0][1]
            
        if lvl > self.topLayer:
            self.topLayer = lvl
            self.entryPt = id
            
    def knn(self, q, k, ef, dist_fn):
        if self.entryPt == -1: return []
        ep = self.entryPt
        for lc in range(self.topLayer, 0, -1):
            if lc < len(self.G[ep]['nbrs']):
                W = self.searchLayer(q, ep, 1, lc, dist_fn)
                if W: ep = W[0][1]
        W = self.searchLayer(q, max(ef, k), 0, dist_fn)
        return W[:k]
        
    def remove(self, id):
        if id not in self.G: return
        for nid, nd in self.G.items():
            for layer in nd['nbrs']:
                if id in layer: layer.remove(id)
        if self.entryPt == id:
            self.entryPt = -1
            for nid in self.G:
                if nid != id:
                    self.entryPt = nid
                    break
        del self.G[id]
        
    def getInfo(self):
        gi = {
            'topLayer': self.topLayer,
            'nodeCount': len(self.G),
            'nodesPerLayer': [],
            'edgesPerLayer': [],
            'nodes': [],
            'edges': []
        }
        maxL = max(self.topLayer + 1, 1)
        gi['nodesPerLayer'] = [0] * maxL
        gi['edgesPerLayer'] = [0] * maxL
        for id, nd in self.G.items():
            gi['nodes'].append({'id': id, 'metadata': nd['item']['metadata'], 'category': nd['item']['category'], 'maxLyr': nd['maxLyr']})
            for lc in range(min(nd['maxLyr'] + 1, maxL)):
                gi['nodesPerLayer'][lc] += 1
                if lc < len(nd['nbrs']):
                    for nid in nd['nbrs'][lc]:
                        if id < nid:
                            gi['edgesPerLayer'][lc] += 1
                            gi['edges'].append({'src': id, 'dst': nid, 'lyr': lc})
        return gi

# --- VECTOR DB ---
class VectorDB:
    def __init__(self, dims):
        self.dims = dims
        self.store = {}
        self.bf = BruteForce()
        self.kdt = KDTree(dims)
        self.hnsw = HNSW(16, 200)
        self.lock = threading.Lock()
        self.nextId = 1
        
    def insert(self, meta, cat, emb, dist_fn):
        with self.lock:
            v = {'id': self.nextId, 'metadata': meta, 'category': cat, 'emb': emb}
            self.nextId += 1
            self.store[v['id']] = v
            self.bf.insert(v)
            self.kdt.insert(v)
            self.hnsw.insert(v, dist_fn)
            return v['id']
            
    def remove(self, id):
        with self.lock:
            if id not in self.store: return False
            del self.store[id]
            self.bf.remove(id)
            self.hnsw.remove(id)
            self.kdt.rebuild(list(self.store.values()))
            return True
            
    def search(self, q, k, metric, algo):
        with self.lock:
            dfn = get_dist_fn(metric)
            t0 = time.time()
            if algo == "bruteforce": raw = self.bf.knn(q, k, dfn)
            elif algo == "kdtree": raw = self.kdt.knn(q, k, dfn)
            else: raw = self.hnsw.knn(q, k, 50, dfn)
            us = int((time.time() - t0) * 1e6)
            
            hits = []
            for d, id in raw:
                if id in self.store:
                    s = self.store[id]
                    hits.append({'id': id, 'metadata': s['metadata'], 'category': s['category'], 'embedding': s['emb'], 'distance': d})
            return {'hits': hits, 'us': us, 'algo': algo, 'metric': metric}
            
    def benchmark(self, q, k, metric):
        with self.lock:
            dfn = get_dist_fn(metric)
            def timer(fn):
                t0 = time.time()
                fn()
                return int((time.time() - t0) * 1e6)
            return {
                'bfUs': timer(lambda: self.bf.knn(q, k, dfn)),
                'kdUs': timer(lambda: self.kdt.knn(q, k, dfn)),
                'hnswUs': timer(lambda: self.hnsw.knn(q, k, 50, dfn)),
                'n': len(self.store)
            }
            
    def all(self):
        with self.lock:
            return list(self.store.values())
            
    def hnswInfo(self):
        with self.lock:
            return self.hnsw.getInfo()
            
    def size(self):
        with self.lock:
            return len(self.store)

# --- TEXT CHUNKER ---
def chunk_text(text, chunk_words=250, overlap_words=30):
    words = text.split()
    if not words: return []
    if len(words) <= chunk_words: return [text]
    
    chunks = []
    step = chunk_words - overlap_words
    for i in range(0, len(words), step):
        end = min(i + chunk_words, len(words))
        chunks.append(" ".join(words[i:end]))
        if end == len(words): break
    return chunks

# --- OLLAMA CLIENT ---
class OllamaClient:
    def __init__(self, host="127.0.0.1", port=11434):
        self.base_url = f"http://{host}:{port}"
        self.embedModel = "nomic-embed-text"
        self.genModel = "llama3.2"
        
    def is_available(self):
        try:
            req = urllib.request.Request(f"{self.base_url}/api/tags")
            with urllib.request.urlopen(req, timeout=2) as res:
                return res.status == 200
        except:
            return False
            
    def embed(self, text):
        try:
            data = json.dumps({"model": self.embedModel, "prompt": text}).encode('utf-8')
            req = urllib.request.Request(f"{self.base_url}/api/embeddings", data=data, headers={'Content-Type': 'application/json'})
            with urllib.request.urlopen(req, timeout=30) as res:
                body = json.loads(res.read().decode('utf-8'))
                return body.get("embedding", [])
        except:
            return []
            
    def generate(self, prompt):
        try:
            data = json.dumps({"model": self.genModel, "prompt": prompt, "stream": False}).encode('utf-8')
            req = urllib.request.Request(f"{self.base_url}/api/generate", data=data, headers={'Content-Type': 'application/json'})
            with urllib.request.urlopen(req, timeout=180) as res:
                body = json.loads(res.read().decode('utf-8'))
                return body.get("response", "")
        except:
            return "ERROR: Ollama unavailable. Run: ollama serve"

# --- DOCUMENT DB ---
class DocumentDB:
    def __init__(self):
        self.store = {}
        self.hnsw = HNSW(16, 200)
        self.bf = BruteForce()
        self.lock = threading.Lock()
        self.nextId = 1
        self.dims = 0
        
    def insert(self, title, text, emb):
        with self.lock:
            if self.dims == 0: self.dims = len(emb)
            item = {'id': self.nextId, 'title': title, 'text': text, 'emb': emb}
            self.nextId += 1
            self.store[item['id']] = item
            vi = {'id': item['id'], 'metadata': title, 'category': 'doc', 'emb': emb}
            self.hnsw.insert(vi, cosine)
            self.bf.insert(vi)
            return item['id']
            
    def search(self, q, k, max_dist=0.7):
        with self.lock:
            if not self.store: return []
            raw = self.bf.knn(q, k, cosine) if len(self.store) < 10 else self.hnsw.knn(q, k, 50, cosine)
            out = []
            for d, id in raw:
                if id in self.store and d <= max_dist:
                    out.append((d, self.store[id]))
            return out
            
    def remove(self, id):
        with self.lock:
            if id not in self.store: return False
            del self.store[id]
            self.hnsw.remove(id)
            self.bf.remove(id)
            return True
            
    def all(self):
        with self.lock:
            return list(self.store.values())
            
    def size(self):
        with self.lock:
            return len(self.store)

# --- DEMO DATA ---
def load_demo(db):
    dist = get_dist_fn("cosine")
    demos = [
        ("Linked List: nodes connected by pointers", "cs", [0.90,0.85,0.72,0.68,0.12,0.08,0.15,0.10,0.05,0.08,0.06,0.09,0.07,0.11,0.08,0.06]),
        ("Binary Search Tree: O(log n) search and insert", "cs", [0.88,0.82,0.78,0.74,0.15,0.10,0.08,0.12,0.06,0.07,0.08,0.05,0.09,0.06,0.07,0.10]),
        ("Dynamic Programming: memoization overlapping subproblems", "cs", [0.82,0.76,0.88,0.80,0.20,0.18,0.12,0.09,0.07,0.06,0.08,0.07,0.08,0.09,0.06,0.07]),
        ("Graph BFS and DFS: breadth and depth first traversal", "cs", [0.85,0.80,0.75,0.82,0.18,0.14,0.10,0.08,0.06,0.09,0.07,0.06,0.10,0.08,0.09,0.07]),
        ("Hash Table: O(1) lookup with collision chaining", "cs", [0.87,0.78,0.70,0.76,0.13,0.11,0.09,0.14,0.08,0.07,0.06,0.08,0.07,0.10,0.08,0.09]),
        ("Calculus: derivatives integrals and limits", "math", [0.12,0.15,0.18,0.10,0.91,0.86,0.78,0.72,0.08,0.06,0.07,0.09,0.07,0.08,0.06,0.10]),
        ("Linear Algebra: matrices eigenvalues eigenvectors", "math", [0.20,0.18,0.15,0.12,0.88,0.90,0.82,0.76,0.09,0.07,0.08,0.06,0.10,0.07,0.08,0.09]),
        ("Probability: distributions random variables Bayes theorem", "math", [0.15,0.12,0.20,0.18,0.84,0.80,0.88,0.82,0.07,0.08,0.06,0.10,0.09,0.06,0.09,0.08]),
        ("Number Theory: primes modular arithmetic RSA cryptography", "math", [0.22,0.16,0.14,0.20,0.80,0.85,0.76,0.90,0.08,0.09,0.07,0.06,0.08,0.10,0.07,0.06]),
        ("Combinatorics: permutations combinations generating functions", "math", [0.18,0.20,0.16,0.14,0.86,0.78,0.84,0.80,0.06,0.07,0.09,0.08,0.06,0.09,0.10,0.07]),
        ("Neapolitan Pizza: wood-fired dough San Marzano tomatoes", "food", [0.08,0.06,0.09,0.07,0.07,0.08,0.06,0.09,0.90,0.86,0.78,0.72,0.08,0.06,0.09,0.07]),
        ("Sushi: vinegared rice raw fish and nori rolls", "food", [0.06,0.08,0.07,0.09,0.09,0.06,0.08,0.07,0.86,0.90,0.82,0.76,0.07,0.09,0.06,0.08]),
        ("Ramen: noodle soup with chashu pork and soft-boiled eggs", "food", [0.09,0.07,0.06,0.08,0.08,0.09,0.07,0.06,0.82,0.78,0.90,0.84,0.09,0.07,0.08,0.06]),
        ("Tacos: corn tortillas with carnitas salsa and cilantro", "food", [0.07,0.09,0.08,0.06,0.06,0.07,0.09,0.08,0.78,0.82,0.86,0.90,0.06,0.08,0.07,0.09]),
        ("Croissant: laminated pastry with buttery flaky layers", "food", [0.06,0.07,0.10,0.09,0.10,0.06,0.07,0.10,0.85,0.80,0.76,0.82,0.09,0.07,0.10,0.06]),
        ("Basketball: fast-paced shooting dribbling slam dunks", "sports", [0.09,0.07,0.08,0.10,0.08,0.09,0.07,0.06,0.08,0.07,0.09,0.06,0.91,0.85,0.78,0.72]),
        ("Football: tackles touchdowns field goals and strategy", "sports", [0.07,0.09,0.06,0.08,0.09,0.07,0.10,0.08,0.07,0.09,0.08,0.07,0.87,0.89,0.82,0.76]),
        ("Tennis: racket volleys groundstrokes and Wimbledon serves", "sports", [0.08,0.06,0.09,0.07,0.07,0.08,0.06,0.09,0.09,0.06,0.07,0.08,0.83,0.80,0.88,0.82]),
        ("Chess: openings endgames tactics strategic board game", "sports", [0.25,0.20,0.22,0.18,0.22,0.18,0.20,0.15,0.06,0.08,0.07,0.09,0.80,0.84,0.78,0.90]),
        ("Swimming: butterfly freestyle backstroke Olympic competition", "sports", [0.06,0.08,0.07,0.09,0.08,0.06,0.09,0.07,0.10,0.08,0.06,0.07,0.85,0.82,0.86,0.80])
    ]
    for meta, cat, emb in demos:
        db.insert(meta, cat, emb, dist)

# --- HTTP SERVER ---
db = VectorDB(DIMS)
docDB = DocumentDB()
ollama = OllamaClient()
load_demo(db)

class ServerHandler(BaseHTTPRequestHandler):
    def send_cors_headers(self):
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Methods', 'GET, POST, DELETE, OPTIONS')
        self.send_header('Access-Control-Allow-Headers', 'Content-Type')
        
    def end_json(self, status, body):
        self.send_response(status)
        self.send_cors_headers()
        self.send_header('Content-Type', 'application/json')
        self.end_headers()
        self.wfile.write(json.dumps(body).encode('utf-8'))
        
    def do_OPTIONS(self):
        self.send_response(204)
        self.send_cors_headers()
        self.end_headers()
        
    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path
        qs = parse_qs(parsed.query)
        
        if path == "/":
            try:
                with open("index.html", "rb") as f:
                    content = f.read()
                self.send_response(200)
                self.send_header('Content-Type', 'text/html')
                self.end_headers()
                self.wfile.write(content)
            except FileNotFoundError:
                self.send_response(404)
                self.end_headers()
            return
            
        if path == "/search":
            v_str = qs.get('v', [''])[0]
            if not v_str:
                self.end_json(400, {"error": "need vector"})
                return
            q = [float(x) for x in v_str.split(',')]
            if len(q) != DIMS:
                self.end_json(400, {"error": f"need {DIMS}D vector"})
                return
            k = int(qs.get('k', ['5'])[0])
            metric = qs.get('metric', ['cosine'])[0]
            algo = qs.get('algo', ['hnsw'])[0]
            out = db.search(q, k, metric, algo)
            self.end_json(200, {
                "results": out['hits'],
                "latencyUs": out['us'],
                "algo": out['algo'],
                "metric": out['metric']
            })
            return
            
        if path == "/items":
            items = db.all()
            res = [{"id": v['id'], "metadata": v['metadata'], "category": v['category'], "embedding": v['emb']} for v in items]
            self.end_json(200, res)
            return
            
        if path == "/benchmark":
            v_str = qs.get('v', [''])[0]
            if not v_str:
                self.end_json(400, {"error": f"need {DIMS}D vector"})
                return
            q = [float(x) for x in v_str.split(',')]
            if len(q) != DIMS:
                self.end_json(400, {"error": f"need {DIMS}D vector"})
                return
            k = int(qs.get('k', ['5'])[0])
            metric = qs.get('metric', ['cosine'])[0]
            b = db.benchmark(q, k, metric)
            self.end_json(200, {"bruteforceUs": b['bfUs'], "kdtreeUs": b['kdUs'], "hnswUs": b['hnswUs'], "itemCount": b['n']})
            return
            
        if path == "/hnsw-info":
            self.end_json(200, db.hnswInfo())
            return
            
        if path == "/doc/list":
            docs = docDB.all()
            res = []
            for d in docs:
                preview = d['text'][:120] + ('...' if len(d['text']) > 120 else '')
                res.append({"id": d['id'], "title": d['title'], "preview": preview, "words": len(d['text'].split())})
            self.end_json(200, res)
            return
            
        if path == "/status":
            self.end_json(200, {
                "ollamaAvailable": ollama.is_available(),
                "embedModel": ollama.embedModel,
                "genModel": ollama.genModel,
                "docCount": docDB.size(),
                "docDims": docDB.dims,
                "demoDims": DIMS,
                "demoCount": db.size()
            })
            return
            
        if path == "/stats":
            self.end_json(200, {
                "count": db.size(),
                "dims": DIMS,
                "algorithms": ["bruteforce", "kdtree", "hnsw"],
                "metrics": ["euclidean", "cosine", "manhattan"]
            })
            return
            
        self.send_response(404)
        self.end_headers()
        
    def do_POST(self):
        parsed = urlparse(self.path)
        path = parsed.path
        
        content_len = int(self.headers.get('Content-Length', 0))
        post_body = self.rfile.read(content_len).decode('utf-8')
        try:
            body = json.loads(post_body) if post_body else {}
        except json.JSONDecodeError:
            body = {}
            
        if path == "/insert":
            meta = body.get('metadata', '')
            cat = body.get('category', '')
            emb = body.get('embedding', [])
            if not meta or len(emb) != DIMS:
                self.end_json(400, {"error": "invalid body"})
                return
            id = db.insert(meta, cat, emb, get_dist_fn("cosine"))
            self.end_json(200, {"id": id})
            return
            
        if path == "/doc/insert":
            title = body.get('title', '')
            text = body.get('text', '')
            if not title or not text:
                self.end_json(400, {"error": "need title and text"})
                return
            chunks = chunk_text(text, 250, 30)
            ids = []
            for i, chunk in enumerate(chunks):
                emb = ollama.embed(chunk)
                if not emb:
                    self.end_json(500, {"error": "Ollama unavailable. Install from https://ollama.com then run: ollama pull nomic-embed-text && ollama pull llama3.2"})
                    return
                chunkTitle = f"{title} [{i+1}/{len(chunks)}]" if len(chunks) > 1 else title
                ids.append(docDB.insert(chunkTitle, chunk, emb))
            self.end_json(200, {"ids": ids, "chunks": len(chunks), "dims": docDB.dims})
            return
            
        if path == "/doc/search":
            question = body.get('question', '')
            k = int(body.get('k', 3))
            if not question:
                self.end_json(400, {"error": "need question"})
                return
            qEmb = ollama.embed(question)
            if not qEmb:
                self.end_json(500, {"error": "Ollama unavailable"})
                return
            hits = docDB.search(qEmb, k)
            res = [{"id": h[1]['id'], "title": h[1]['title'], "distance": h[0]} for h in hits]
            self.end_json(200, {"contexts": res})
            return
            
        if path == "/doc/ask":
            question = body.get('question', '')
            k = int(body.get('k', 3))
            if not question:
                self.end_json(400, {"error": "need question"})
                return
            qEmb = ollama.embed(question)
            if not qEmb:
                self.end_json(500, {"error": "Ollama unavailable"})
                return
            hits = docDB.search(qEmb, k)
            ctx = ""
            for i, h in enumerate(hits):
                ctx += f"[{i+1}] {h[1]['title']}:\n{h[1]['text']}\n\n"
            prompt = (
                "You are a helpful assistant. Answer the user's question directly. "
                "Use the provided context if it contains relevant information. "
                "If it doesn't, just use your own general knowledge. "
                "IMPORTANT: Do NOT mention the 'context', 'provided text', or say things like 'the context doesn't mention'. "
                "Just answer the question naturally.\n\n"
                f"Context:\n{ctx}Question: {question}\n\nAnswer:"
            )
            answer = ollama.generate(prompt)
            res_hits = [{"id": h[1]['id'], "title": h[1]['title'], "text": h[1]['text'], "distance": h[0]} for h in hits]
            self.end_json(200, {"answer": answer, "model": ollama.genModel, "contexts": res_hits, "docCount": docDB.size()})
            return
            
        self.send_response(404)
        self.end_headers()
        
    def do_DELETE(self):
        parsed = urlparse(self.path)
        path = parsed.path
        
        m1 = re.match(r'^/delete/(\d+)$', path)
        if m1:
            id = int(m1.group(1))
            ok = db.remove(id)
            self.end_json(200, {"ok": ok})
            return
            
        m2 = re.match(r'^/doc/delete/(\d+)$', path)
        if m2:
            id = int(m2.group(1))
            ok = docDB.remove(id)
            self.end_json(200, {"ok": ok})
            return
            
        self.send_response(404)
        self.end_headers()

def run():
    port = 8080
    server_address = ('', port)
    httpd = HTTPServer(server_address, ServerHandler)
    ollama_up = ollama.is_available()
    print("=== VectorDB Engine ===")
    print(f"http://localhost:{port}")
    print(f"{db.size()} demo vectors | {DIMS} dims | HNSW+KD-Tree+BruteForce")
    print("Ollama: " + ("ONLINE" if ollama_up else "OFFLINE (install from ollama.com)"))
    if ollama_up:
        print(f"  embed model: {ollama.embedModel}  gen model: {ollama.genModel}")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    httpd.server_close()

if __name__ == '__main__':
    run()
