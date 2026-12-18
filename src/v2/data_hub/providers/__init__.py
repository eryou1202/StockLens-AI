"""Market data upgrade v2 (isolated standalone package).

This package is intentionally self-contained and must never write to data/v2 or
import/execute production replacement paths until review approval is granted.
"""
from .models import QuoteSnapshot, SyncStats, ValidationError

__all__ = ["QuoteSnapshot", "SyncStats", "ValidationError"]
__version__ = "2.0.0-standalone"
