"""FastAPI REST layer separated from core NLP/IR business logic."""

from .routes import create_router

__all__ = ["create_router"]
