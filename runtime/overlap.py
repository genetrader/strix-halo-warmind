"""Portable orchestration core for trial 1459. The caller owns the hardware adapters."""
from concurrent.futures import ThreadPoolExecutor
from time import monotonic

from .kv_bridge import Catalog, pack


def overlap(convert, load_and_calibrate, dispatch, positions, requests):
    """Call with prefill workers stopped and both snapshots preserved.

    convert(position) returns a verified Prefix only after all three ranks have
    persisted and verified their own state. load_and_calibrate() returns a context
    manager that holds the calibrated TP3 owners until dispatch has completed.
    dispatch must consume the stream before returning. Keep adapter cleanup local
    to each callback, including cleanup on errors.
    """
    start = monotonic()

    def prepare():
        entries = []
        for position in positions:
            item = convert(position)
            if item.end != position:
                raise ValueError("Unexpected snapshot position")
            if entries and (item.parent, item.start, item.prefix_hash) != (
                    entries[0].parent, entries[0].start, entries[0].prefix_hash):
                raise ValueError("Checkpoints disagree about the shared base")
            entries.append(item)
        return Catalog(entries), monotonic() - start

    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(prepare)
        with load_and_calibrate() as owner:
            ready = monotonic()
            catalog, converted = future.result()
            waited = monotonic() - ready
            jobs = []
            for ids in requests:
                match = catalog.lookup(pack(ids))
                if match is None:
                    raise ValueError("No matching checkpoint, run full prefill")
                jobs.append(match)
            timing = {"cache_ready": converted, "owner_ready": ready - start,
                      "wait_after_owner": waited, "dispatch": monotonic() - start}
            return dispatch(owner, jobs), timing
