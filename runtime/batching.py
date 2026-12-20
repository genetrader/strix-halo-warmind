"""Three-lane TP3 scheduling. Mirror the same operations on all three workers."""
from itertools import islice, permutations
from collections import deque
from dataclasses import dataclass, field

@dataclass
class Stream:
    key: str
    start: int
    limit: int
    stops: frozenset
    shadow: bool = False
    ticket: int = -1
    consumed: int = 0
    result: list = field(default_factory=list)
    reason: str = ''
    suffix: tuple = ()

class Scheduler:

    def __init__(self):
        self.queue = deque()
        self.slots = [None] * 3
        self.number = [0] * 3
        self.step = 0

    def submit(self, key, pos, limit, stops=(), *, suffix):
        suffix = tuple(suffix)
        if type(pos) != int or pos < 1024 or pos > 262138 or (not suffix) or any((type(t) != int or not 0 <= t < 129280 for t in suffix)):
            raise ValueError('suffix')
        if type(limit) != int or limit < 1 or pos < 1024 or (pos + len(suffix) + limit + 5 > 262144):
            raise ValueError('context')
        stops = frozenset(stops)
        if any((type(t) != int or not 0 <= t < 129280 for t in stops)):
            raise ValueError('stop')
        request = Stream(key, pos, limit, stops, suffix=suffix)
        self.queue.append(request)
        return request

    def advance(self, worker):
        if not self.queue and (not any((x and (not x.shadow) for x in self.slots))):
            return None

        def bind(i, x):
            x.ticket = self.number[i] * 3 + i
            self.number[i] += 1
            self.slots[i] = x
        for i, x in enumerate(self.slots):
            if self.queue and (not x or x.shadow):
                bind(i, self.queue.popleft())
        source = next((x for x in self.slots if x and (not x.shadow)))
        for i, x in enumerate(self.slots):
            if not x or (x.shadow and x.start + x.consumed + 6 > 262144):
                bind(i, Stream(source.key, source.start, 0, frozenset(), True))
        batch = [self.slots[(self.step + j) % 3] for j in range(3)]
        batch.sort(key=lambda x: x.shadow)
        worker.inputs = [x.suffix[x.consumed:x.consumed + 6] for x in batch]

        def bound(x):
            if x.shadow:
                return (6, 129280, 0)
            left = x.limit - len(x.result)
            pending = len(x.suffix) - x.consumed
            final = (pending if pending <= 6 and left == 1 else 0) if pending > 0 else left if left <= 6 else 0
            return (min(6, left), min(x.stops, default=129280), final)
        worker.bounds = [bound(x) for x in batch]
        output = worker.paired([x.key for x in batch], [x.start + x.consumed for x in batch], [x.ticket for x in batch], active_count=sum((not x.shadow for x in batch)))
        for j in range(3):
            ids = output['emit' + str(j)]
            if not 1 <= len(ids) <= 6 or len(ids) != output['keep' + str(j)] or ids[-1] != output['next' + str(j)] or any((type(t) != int or not 0 <= t < 129280 for t in ids)):
                raise ValueError('worker output')
        events = []
        for j, x in enumerate(batch):
            ids = output['emit' + str(j)]
            pending = len(x.suffix) - x.consumed
            if pending > 0 and len(ids) != min(6, pending):
                raise ValueError('suffix length')
            x.consumed += len(ids)
            if x.shadow:
                continue
            if pending > 6:
                continue
            if pending > 0:
                ids = ids[-1:]
            before = len(x.result)
            for token in ids:
                if token in x.stops:
                    x.reason = 'stop'
                    break
                x.result.append(token)
                if len(x.result) == x.limit:
                    x.reason = 'length'
                    break
            if x.reason:
                self.slots[x.ticket % 3] = None
            events.append((x.ticket, x.result[before:], x.reason))
        self.step += 1
        return (batch, output, events)

class Turns(Scheduler):
    """Retain only the inputs actually processed into the cache. A final prediction is still unprocessed."""

    def __init__(self):
        super().__init__()
        self.retained = {}
        self.owner = None

    def submit(self, key, pos, limit, stops=(), *, suffix):
        x = super().submit(key, pos, limit, stops, suffix=suffix)
        x.reused = 0
        if len(self.queue) != 1:
            return x
        best = None
        for slot, (ticket, k, p, ids) in self.retained.items():
            if self.slots[slot] is not None or self.number[slot] * 3 + slot != ticket + 3:
                continue
            if (key, pos) != (k, p) or len(ids) >= len(x.suffix) or x.suffix[:len(ids)] != ids:
                continue
            if best is None or len(ids) > best[0]:
                best = (len(ids), slot, ticket)
        if best:
            x.reused, slot, x.ticket = best
            x.consumed = x.reused
            self.slots[slot] = self.queue.popleft()
            del self.retained[slot]
        return x

    def advance(self, worker):
        if self.owner is None:
            self.owner = worker
        if worker is not self.owner:
            raise ValueError('different worker')
        result = super().advance(worker)
        if result is None:
            return None
        batch, out, events = result
        for j, x in enumerate(batch):
            slot = x.ticket % 3
            self.retained.pop(slot, None)
            if x.shadow or not x.reason:
                continue
            if x.consumed <= len(x.suffix) + len(x.result):
                ids = x.suffix + tuple(x.result[:x.consumed - len(x.suffix)])
                assert len(ids) == x.consumed
                self.retained[slot] = (x.ticket, x.key, x.start, ids)
        return result

class Dynamic(Turns):
    """Apply ordered admissions and cancellations after each worker window."""

    def __init__(self):
        super().__init__()
        self.requests = {}

    def begin(self):
        if self.queue or any((x and (not x.shadow) for x in self.slots)):
            raise ValueError('group active')
        self.requests.clear()

    def update(self, at, ops, catalog, events):
        if type(at) != int or at != self.step or (not isinstance(ops, list)) or (len(ops) > 32):
            raise ValueError('sequence')
        for op in ops:
            if not isinstance(op, list) or len(op) < 2:
                raise ValueError('operation')
            kind, rid = op[:2]
            if type(rid) != int or not 0 <= rid < 2 ** 31:
                raise ValueError('id')
            if kind == 'add' and len(op) == 6:
                if rid in self.requests:
                    raise ValueError('duplicate')
                _, _, key, n, suffix, stops = op
                if key not in catalog or not isinstance(suffix, list) or (not isinstance(stops, list)):
                    raise ValueError('request')
                x = self.submit(key, catalog[key][0], n, stops, suffix=suffix)
                self.requests[rid] = x
            elif kind == 'cancel' and len(op) == 2:
                x = self.requests.get(rid)
                if x is None:
                    raise ValueError('unknown')
                if x.reason:
                    continue
                if x.ticket < 0:
                    i = next((i for i, y in enumerate(self.queue) if y is x))
                    del self.queue[i]
                else:
                    slot = x.ticket % 3
                    if self.slots[slot] is not x:
                        raise RuntimeError('stale slot')
                    self.slots[slot] = None
                    self.retained.pop(slot, None)
                    for i, (ticket, ids, reason) in enumerate(events):
                        if ticket == x.ticket:
                            events[i] = (ticket, ids, 'cancelled')
                            break
                    else:
                        events.append((x.ticket, [], 'cancelled'))
                x.reason = 'cancelled'
            else:
                raise ValueError('operation')

class Preserving(Dynamic):
    """Maximize reusable input rows, breaking ties by retaining longer histories."""
    enabled = True

    def submit(self, *args, **kwargs):
        if not self.enabled:
            return super().submit(*args, **kwargs)
        x = Scheduler.submit(self, *args, **kwargs)
        x.reused = 0
        return x

    def match(self, x, i):
        if self.slots[i] is not None or i not in self.retained:
            return 0
        t, k, p, ids = self.retained[i]
        if t + 3 != 3 * self.number[i] + i or (k, p) != (x.key, x.start):
            return 0
        n = len(ids)
        return n if n < len(x.suffix) and x.suffix[:n] == ids else 0

    def advance(self, worker):
        if self.owner is not None and self.owner is not worker:
            raise ValueError('different worker')
        if self.enabled and self.queue:
            free = [i for i, x in enumerate(self.slots) if x is None or x.shadow]
            batch = list(islice(self.queue, len(free)))
            if batch:

                def score(slots):
                    hits = sum((self.match(x, i) for x, i in zip(batch, slots)))
                    lost = 0
                    if getattr(self, 'hold1277', False) and getattr(self, 'protect1279', False):
                        for i in slots:
                            if i not in self.retained:
                                continue
                            t, k, p, ids = self.retained[i]
                            if t + 3 == 3 * self.number[i] + i and p + len(ids) <= 262138:
                                lost += len(ids)
                    return (hits, -lost)
                slots = max(permutations(free, len(batch)), key=score)
                for i in slots:
                    x = self.queue.popleft()
                    n = self.match(x, i)
                    if n:
                        x.ticket = self.retained[i][0]
                        x.consumed = x.reused = n
                    else:
                        x.ticket = 3 * self.number[i] + i
                        self.number[i] += 1
                    self.retained.pop(i, None)
                    self.slots[i] = x
        held = {}
        if self.enabled and any((x and (not x.shadow) for x in self.slots)):
            for i, (ticket, key, start, ids) in self.retained.items():
                if self.slots[i] is not None or ticket + 3 != 3 * self.number[i] + i:
                    continue
                if start + len(ids) > 262138:
                    continue
                if not getattr(self, 'hold1277', False):
                    continue
                held[i] = self.retained[i]
                self.slots[i] = Stream(key, start, 0, frozenset(), shadow=True, ticket=ticket, consumed=len(ids))
        result = super().advance(worker)
        for i, item in held.items():
            assert self.slots[i].shadow and self.slots[i].ticket == item[0]
            self.slots[i] = None
            self.retained[i] = item
        return result

class ContinuousBatch(Preserving):
    """Keep exact, committed histories eligible for reuse between HTTP requests."""
    group = -1

    def begin(self):
        super().begin()
        if self.group < 0:
            self.retained.clear()
        self.group += 1
        self.enabled = True
        self.hold1277 = True
        self.protect1279 = True
