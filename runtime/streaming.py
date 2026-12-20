"""Loopback streaming for prompts with a verified persistent TP3 prefix."""
from .kv_bridge import Catalog, pack
from .batching import ContinuousBatch, Dynamic
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import select, socket, codecs, threading, time, json, queue, secrets
from collections import deque

class StreamServer:

    def close(self):
        self.http.shutdown()
        self.http.server_close()
        self.thread.join()
        for out in self.clients.values():
            out.put(None)
        while not self.pending.empty():
            self.pending.get()[-2].put(None)

    def live(self):
        return bool(self.q.queue) or any((x and (not x.shadow) for x in self.q.slots))

    def tick(self, admit=0, cancel=()):
        q = self.q
        w = self.worker
        ops = []
        for _ in range(admit):
            key, suffix, n, out, t = self.pending.get(timeout=8)
            rid = self.next_id
            self.next_id += 1
            self.clients[rid] = out
            ops.append(['add', rid, key, n, suffix, []])
        idle = not self.live()
        if idle:
            if cancel or not ops:
                raise ValueError('empty group')
            q.begin()
            q.update(q.step, ops, self.catalog, [])
            w.group819 = ops
            w.delta820 = []
        else:
            w.delta820 = ops + [['cancel', i] for i in cancel]
        batch, _, events = q.advance(w)
        ids = {id(x): rid for rid, x in q.requests.items()}
        rows = [None if x.shadow else ids[id(x)] for x in batch]
        q.update(q.step, w.delta820, self.catalog, events)
        tickets = {x.ticket: ids[id(x)] for x in batch if not x.shadow}
        for ticket, tokens, reason in events:
            rid = tickets[ticket]
            self.clients[rid].put(dict(id=rid, seq=q.step - 1, tokens=tokens, reason=reason))
        for rid in cancel:
            x = q.requests[rid]
            if x.ticket < 0:
                self.clients[rid].put(dict(id=rid, seq=q.step - 1, tokens=[], reason=x.reason))
        self.windows.append(rows)
        return rows

class Completions(StreamServer):
    """A local, greedy, streaming text completion endpoint. Requires a bound TP3 worker and tokenizer."""

    def __init__(self, worker, bindings, tok, scheduler=None):
        self.admissions = {}
        bindings = tuple(bindings)
        self.worker = worker
        if not bindings:
            raise ValueError('expected verified checkpoints')
        self.q = scheduler if scheduler is not None else ContinuousBatch()
        if self.q.step != worker.seq or self.q.queue or any((x and (not x.shadow) for x in self.q.slots)):
            raise ValueError('scheduler not at a worker boundary')
        self.q.hold1277 = True
        self.q.requests.clear()
        self.catalog = {p.key: (p.end, None) for p in bindings}
        if worker.seq:
            loaded = {b.key: b.env() for b in worker.prefixes}
            if any((loaded.get(b.key) != b.env() for b in bindings)):
                raise ValueError('requested prefix not bound on active worker')
        else:
            worker.prefixes = list(bindings)
        worker.queue1138 = self.q.queue
        worker.delta820 = []
        self.clients = {}
        self.pending = queue.Queue()
        self.secret = secrets.token_hex(32)
        self.windows = deque(maxlen=512)
        self.next_id = 0
        self.tokenizer_lock = threading.Lock()
        self.failure = None
        self.done = threading.Event()
        self.wake = threading.Event()
        self.index = Catalog(bindings)
        self.capacity = threading.BoundedSemaphore(5)
        owner = self

        class Handler(BaseHTTPRequestHandler):

            def log_message(self, *args):
                pass

            def do_POST(self):
                self.connection.settimeout(550)
                if owner.done.is_set() or owner.failure:
                    return self.send_error(503)
                if self.path != '/v1/completions' or self.headers.get('Authorization') != 'Bearer ' + owner.secret:
                    return self.send_error(403)
                try:
                    n = int(self.headers.get('Content-Length', '0'))
                    if not 0 < n <= 2500000:
                        raise ValueError()
                    body = self.rfile.read(n)
                except ValueError:
                    return self.send_error(400)
                if not owner.capacity.acquire(False):
                    return self.send_error(429)
                try:
                    self.serve(body)
                finally:
                    owner.capacity.release()

            def serve(self, body):
                try:
                    obj = json.loads(body)
                    if not isinstance(obj, dict) or set(obj) != {'model', 'prompt', 'max_tokens', 'temperature', 'stream'} or obj['model'] != 'warmind-tp3' or (obj['temperature'] != 0) or (obj['stream'] is not True):
                        raise ValueError()
                    prompt = obj['prompt']
                    if isinstance(prompt, str):
                        with owner.tokenizer_lock:
                            ids = tok.encode(prompt.encode())
                    elif type(prompt) is list and 0 < len(prompt) <= 262144 and all((type(t) is int and 0 <= t < 129280 for t in prompt)):
                        ids = prompt
                    else:
                        raise ValueError('expected text or token IDs')
                    limit = obj['max_tokens']
                    if type(limit) != int or limit < 1:
                        raise ValueError()
                    if len(ids) > 262144:
                        raise ValueError()
                    packed = pack(ids)
                    hit = owner.index.lookup(packed)
                    if not hit:
                        return self.send_error(409, 'no verified prefix with suffix')
                    entry, tail = hit
                    suffix = list(tail)
                    seed = []
                    if len(suffix) > 1536:
                        return self.send_error(409, 'suffix requires prefill')
                    Dynamic().submit(entry.key, entry.end, limit, suffix=suffix)
                except (ValueError, TypeError, AttributeError):
                    return self.send_error(400)
                out = queue.Queue()
                out.closed = threading.Event()
                try:
                    self.stream(out, suffix, limit, entry.key, seed)
                except OSError:
                    pass
                finally:
                    out.closed.set()
                    owner.wake.set()

            def stream(self, out, suffix, limit, key, seed):
                owner.pending.put((key, suffix, limit, out, time.perf_counter()))
                owner.wake.set()
                if owner.done.is_set() or owner.failure:
                    return self.send_error(503)
                self.send_response(200)
                self.send_header('Content-Type', 'text/event-stream')
                self.send_header('Cache-Control', 'no-store')
                self.end_headers()
                decoder = codecs.getincrementaldecoder('utf-8')(errors='replace')
                while True:
                    if select.select([self.connection], [], [], 0)[0] and (not self.connection.recv(1, socket.MSG_PEEK)):
                        return
                    try:
                        event = out.get(timeout=0.025)
                    except queue.Empty:
                        if owner.failure or not owner.runner.is_alive():
                            return
                        continue
                    if event is None:
                        return
                    with owner.tokenizer_lock:
                        text = decoder.decode(tok.decode(seed + event['tokens']), final=bool(event['reason']))
                    seed = []
                    data = {'id': 'cmpl-' + str(event['id']), 'object': 'text_completion', 'model': 'warmind-tp3', 'choices': [{'index': 0, 'text': text, 'finish_reason': event['reason'] or None}]}
                    self.wfile.write(b'data: ' + json.dumps(data).encode() + b'\n\n')
                    if event['reason']:
                        self.wfile.write(b'data: [DONE]\n\n')
                    self.wfile.flush()
                    if event['reason']:
                        return
        self.http = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        self.thread = threading.Thread(target=self.http.serve_forever, daemon=True)
        self.thread.start()
        self.runner = threading.Thread(target=self.run, daemon=True)
        self.runner.start()

    def run(self):
        try:
            while not self.done.is_set() or self.live() or (not self.pending.empty()):
                if not self.live() and self.pending.empty():
                    self.wake.wait(0.1)
                    self.wake.clear()
                    continue
                cancel = [rid for rid, x in self.q.requests.items() if not x.reason and self.clients[rid].closed.is_set()]
                with self.pending.mutex:
                    for item in list(self.pending.queue):
                        if item[-2].closed.is_set():
                            self.pending.queue.remove(item)
                    count = min(3, len(self.pending.queue))
                if self.live() or count:
                    rows = self.tick(count, cancel)
                    for rid in rows:
                        if rid is not None and rid not in self.admissions:
                            x = self.q.requests[rid]
                            self.admissions[rid] = (x.start, len(x.suffix), x.reused, x.key)
                    for rid, x in list(self.q.requests.items()):
                        if x.reason:
                            self.clients.pop(rid, None)
                            self.q.requests.pop(rid)
                    while len(self.admissions) > 512:
                        self.admissions.pop(next(iter(self.admissions)))
        except BaseException as e:
            self.failure = e
            for out in self.clients.values():
                out.put(None)
            while not self.pending.empty():
                self.pending.get()[-2].put(None)

    def close(self):
        self.done.set()
        self.wake.set()
        self.runner.join(560)
        super().close()
        if self.failure:
            raise self.failure
        if self.runner.is_alive():
            raise RuntimeError('scheduler did not drain')
