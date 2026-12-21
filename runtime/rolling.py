"""Portable admission logic from 1704. A single scheduler owns this object."""
from .kv_bridge import Catalog, Prefix


class VerifiedBindings:
    """The caller verifies rank files and journal commits before publication."""

    def __init__(self, initial=(), capacity=150):
        self.capacity = capacity
        self.visible = {}
        self.index = Catalog([])
        self.publish(initial)
        self.bound = set(self.visible)

    def publish(self, entries):
        updated = self.visible.copy()
        for entry in entries:
            if not isinstance(entry, Prefix):
                raise ValueError("invalid entry")
            if updated.setdefault(entry.key, entry) != entry:
                raise ValueError("conflicting checkpoint")
        if len(updated) > self.capacity:
            raise ValueError("plan capacity")
        index = Catalog(updated.values())
        self.visible = updated
        # HTTP readers can finish a lookup on the previous immutable catalog.
        self.index = index

    def extensions(self, requested):
        """Preserve FIFO order. Include only missing keys for this admission."""
        return tuple(self.visible[key] for key in dict.fromkeys(requested)
                     if key not in self.bound)

    def acknowledge(self, requested, installed):
        """Call after all ranks accept the same extension."""
        entries = self.extensions(requested)
        if tuple(installed) != entries:
            raise ValueError("rank binding mismatch")
        self.bound.update(e.key for e in entries)

    def reset_worker(self):
        self.bound.clear()
