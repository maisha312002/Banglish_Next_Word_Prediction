"""Banglish Keys: web server.

Run:  python server.py                      (uses ./model_bundle next to the app folder)
      python server.py --bundle "E:\\path\\to\\app_bundle_<run>"
Then open http://localhost:8000
"""
import argparse
import glob
import os
import sys

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from core import BanglishPredictor

HERE = os.path.dirname(os.path.abspath(__file__))
APP_ROOT = os.path.dirname(HERE)


def find_bundle(cli_path):
    candidates = [cli_path, os.environ.get("BANGLISH_BUNDLE"), os.path.join(APP_ROOT, "model_bundle")]
    candidates += sorted(glob.glob(os.path.join(APP_ROOT, "..", "outputs", "app_bundle_*")), key=os.path.getmtime, reverse=True)
    for c in candidates:
        if c and os.path.exists(os.path.join(c, "config.json")):
            return os.path.abspath(c)
    sys.exit("No model bundle found. Run section 17 of the notebook, then copy the folder 'outputs/app_bundle_<run>' "
             "into the app folder and rename it to 'model_bundle' (or pass --bundle <path>).")


class TextIn(BaseModel):
    text: str = Field("", max_length=2000)
    k: int = Field(5, ge=1, le=10)


def create_app(bundle):
    predictor = BanglishPredictor(bundle)
    print(f"Model loaded from {bundle} on {predictor.device}")
    app = FastAPI(title="Banglish Keys API")
    app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

    @app.get("/api/health")
    def health():
        return {"status": "ok", **predictor.info()}

    @app.post("/api/predict")
    def predict(body: TextIn):
        try:
            return predictor.suggest(body.text, body.k)
        except Exception as e:  # keep the UI alive and show the reason
            raise HTTPException(status_code=500, detail=str(e))

    @app.post("/api/explain")
    def explain(body: TextIn):
        try:
            return predictor.explain(body.text)
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

    @app.get("/config.json")
    def page_config():   # tells the page that a python backend is running (the static version has its own file)
        return {"mode": "server"}

    app.mount("/", StaticFiles(directory=os.path.join(APP_ROOT, "frontend"), html=True), name="frontend")
    return app


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default=None, help="folder exported by notebook section 17")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no-browser", action="store_true", help="do not open the browser automatically")
    args = ap.parse_args()
    app = create_app(find_bundle(args.bundle))
    url = f"http://localhost:{args.port}"
    print(f"Open {url} in your browser (press Ctrl+C here to stop the app)")
    if not args.no_browser:
        import threading, webbrowser
        threading.Timer(1.5, lambda: webbrowser.open(url)).start()
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
