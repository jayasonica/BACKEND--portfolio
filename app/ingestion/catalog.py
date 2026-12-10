"""Thread-safe Document Ingestion Engine supporting live change detection and re-indexing."""

from __future__ import annotations

import hashlib
import threading
from pathlib import Path
from typing import Optional

from app.models import KnowledgeCatalog

from .parser import PortfolioDocumentParser


class DocumentIngestionEngine:
    """Manages loading, caching, hash-based change detection, and reloading of `input.txt`."""

    def __init__(self, knowledge_base_path: Path) -> None:
        self._path = Path(knowledge_base_path)
        self._parser = PortfolioDocumentParser()
        self._lock = threading.RLock()
        self._catalog: Optional[KnowledgeCatalog] = None

    @property
    def knowledge_base_path(self) -> Path:
        return self._path

    def load(self, path: Optional[Path] = None) -> KnowledgeCatalog:
        """Load and parse the knowledge base file into a structured KnowledgeCatalog."""
        with self._lock:
            target = Path(path) if path is not None else self._path
            if not target.exists():
                raise FileNotFoundError(f"Knowledge base file not found: {target}")
            self._path = target
            self._catalog = self._parser.parse_file(target)
            return self._catalog

    def get_catalog(self) -> KnowledgeCatalog:
        """Return cached catalog, loading automatically on first access."""
        with self._lock:
            if self._catalog is None:
                return self.load()
            return self._catalog

    def has_changed(self) -> bool:
        """Return True if the file content on disk differs from the loaded SHA-256 hash."""
        with self._lock:
            if self._catalog is None or not self._path.exists():
                return True
            current_hash = hashlib.sha256(self._path.read_bytes()).hexdigest()
            return current_hash != self._catalog.content_hash

    def reload(self, force: bool = True) -> tuple[KnowledgeCatalog, bool]:
        """
        Re-parse the knowledge base file.
        Returns `(catalog, changed)` where `changed` indicates whether the SHA-256 hash changed.
        """
        with self._lock:
            prev_hash = self._catalog.content_hash if self._catalog else None
            if not force and not self.has_changed() and self._catalog is not None:
                return self._catalog, False
            catalog = self.load(self._path)
            return catalog, (prev_hash != catalog.content_hash)
