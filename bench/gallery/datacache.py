"""Content-addressed data cache for the gallery notebooks.

Notebooks load data with ``pm.get_data(name)`` (an HTTPS fetch from pymc-examples main) or
with ``pandas.read_csv(url)``. ``install`` patches both so that:

- ``pm.get_data(name)`` is served from the pinned pymc-examples checkout
  (``examples/data/<name>``) when the file is there, which needs no network and matches the
  pinned notebooks; otherwise the URL is fetched through the cache;
- an ``http(s)`` URL given to ``pandas.read_csv`` / ``read_table`` is fetched once, stored as
  ``<cache>/blobs/<sha256>`` and read from there afterwards.

Every served file is recorded (URL or pinned path, sha256, size, fetch date) in
``<cache>/index.json`` and passed to ``on_record`` so the run log carries its provenance.
With ``offline=True`` (cluster jobs) nothing is downloaded: a miss raises.

The cache lives under ``.cache/`` and is git-ignored; nothing in it is redistributed.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import io
import json
import os
import pathlib
import tempfile
import urllib.request

__all__ = ["DataCache", "install"]


def _sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


class DataCache:
    def __init__(self, root, examples_root=None, pinned_sha=None, offline=False, on_record=None):
        self.root = pathlib.Path(root)
        self.blobs = self.root / "blobs"
        self.blobs.mkdir(parents=True, exist_ok=True)
        self.index_path = self.root / "index.json"
        self.examples_root = pathlib.Path(examples_root) if examples_root else None
        self.pinned_sha = pinned_sha
        self.offline = offline
        self.on_record = on_record or (lambda rec: None)

    # -------------------------------------------------------------- index
    def _index(self) -> dict:
        try:
            return json.loads(self.index_path.read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            return {}

    def _save_index(self, idx: dict):
        # atomic replace, so a killed run never leaves a truncated index
        fd, tmp = tempfile.mkstemp(dir=self.root, prefix=".index.")
        with os.fdopen(fd, "w") as f:
            json.dump(idx, f, indent=1, sort_keys=True)
        os.replace(tmp, self.index_path)

    # -------------------------------------------------------------- fetch
    def fetch_url(self, url: str) -> pathlib.Path:
        """Return the cached blob for ``url``, downloading it once if needed."""
        idx = self._index()
        ent = idx.get(url)
        if ent and (self.blobs / ent["sha256"]).exists():
            self.on_record(dict(ent, url=url, cache="hit"))
            return self.blobs / ent["sha256"]
        if self.offline:
            raise FileNotFoundError(f"offline and not cached: {url}")
        with urllib.request.urlopen(url, timeout=120) as h:   # noqa: S310 (http(s) only, checked by caller)
            content = h.read()
        sha = _sha256(content)
        blob = self.blobs / sha
        if not blob.exists():
            fd, tmp = tempfile.mkstemp(dir=self.blobs, prefix=".blob.")
            with os.fdopen(fd, "wb") as f:
                f.write(content)
            os.replace(tmp, blob)
        ent = dict(sha256=sha, bytes=len(content), source="url",
                   fetched=_dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"))
        idx[url] = ent
        self._save_index(idx)
        self.on_record(dict(ent, url=url, cache="miss"))
        return blob

    def get_data(self, filename: str, base_url: str) -> io.BytesIO:
        """``pm.get_data`` replacement: pinned checkout first, then the cached URL."""
        if self.examples_root is not None:
            p = self.examples_root / "examples" / "data" / filename
            if p.is_file():
                content = p.read_bytes()
                self.on_record(dict(url=base_url.format(filename=filename), source="pinned-checkout",
                                    path=f"examples/data/{filename}", pinned_sha=self.pinned_sha,
                                    sha256=_sha256(content), bytes=len(content), cache="pinned"))
                return io.BytesIO(content)
        return io.BytesIO(self.fetch_url(base_url.format(filename=filename)).read_bytes())


def _is_url(x) -> bool:
    return isinstance(x, str) and x.startswith(("http://", "https://"))


def install(cache: DataCache):
    """Patch ``pymc.get_data`` and pandas' URL readers to go through ``cache``.

    Returns a function that undoes the patches.
    """
    import pandas as pd
    import pymc as pm
    import pymc.data as pmd

    base_url = getattr(pmd, "BASE_URL", "https://raw.githubusercontent.com/pymc-devs/pymc-examples/main/examples/data/{filename}")
    saved = [(pm, "get_data", pm.get_data), (pmd, "get_data", pmd.get_data)]

    def get_data(filename):
        return cache.get_data(filename, base_url)

    get_data.__doc__ = pmd.get_data.__doc__
    pm.get_data = get_data
    pmd.get_data = get_data

    def wrap(fn):
        def reader(filepath_or_buffer, *args, **kwargs):
            if _is_url(filepath_or_buffer):
                url = filepath_or_buffer.split("?", 1)[0]
                comp = {".gz": "gzip", ".bz2": "bz2", ".zip": "zip", ".xz": "xz", ".zst": "zstd"}
                for ext, c in comp.items():   # the blob has no extension to infer it from
                    if url.endswith(ext):
                        kwargs.setdefault("compression", c)
                filepath_or_buffer = str(cache.fetch_url(filepath_or_buffer))
            return fn(filepath_or_buffer, *args, **kwargs)
        reader.__wrapped__ = fn
        return reader

    for name in ("read_csv", "read_table"):
        saved.append((pd, name, getattr(pd, name)))
        setattr(pd, name, wrap(getattr(pd, name)))

    def undo():
        for mod, name, fn in saved:
            setattr(mod, name, fn)
    return undo
