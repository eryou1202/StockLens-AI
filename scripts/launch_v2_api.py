import argparse
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--export",action="store_true",help="Export contract and real samples, then exit")
    options = parser.parse_args()
    if options.export:
        from src.v2.api.export import export
        export()
    else:
        import uvicorn
        uvicorn.run("src.v2.api.app:app",host="127.0.0.1",port=8000)

