"""Rebuild the independent execution replay from published, unmodified archives."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.v3.operations.audit import build

if __name__=='__main__':
    build()
