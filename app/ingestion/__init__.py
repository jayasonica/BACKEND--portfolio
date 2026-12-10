"""Document ingestion and dynamic knowledge catalog construction."""

from .catalog import DocumentIngestionEngine
from .cms_sync import build_merged_kb_text, fetch_cms_snapshot, load_merged_from_cms
from .parser import PortfolioDocumentParser

__all__ = [
    "DocumentIngestionEngine",
    "PortfolioDocumentParser",
    "build_merged_kb_text",
    "fetch_cms_snapshot",
    "load_merged_from_cms",
]
