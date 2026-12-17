"""Launch on loopback only."""
from pathlib import Path
import subprocess

BASE = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    raise SystemExit(subprocess.call([
        str(BASE / ".venv/Scripts/python.exe"), "-m", "streamlit", "run", "src/v2/ui_app/app.py",
        "--server.address=127.0.0.1", "--server.headless=false", "--browser.gatherUsageStats=false",
        "--theme.base=light", "--theme.backgroundColor=#F7F9FC", "--theme.primaryColor=#2563EB",
        "--theme.secondaryBackgroundColor=#FFFFFF", "--theme.textColor=#1E293B",
    ], cwd=BASE))
