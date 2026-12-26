# Spend It Right — EnCode × Live2.ai (Solo Build)

## Quick Local Setup

1. Activate the virtual environment and copy `.env.example` to `.env`:
   ```powershell
   .\.venv\Scripts\Activate.ps1
   Copy-Item .env.example .env
   ```
2. Install full ML, evaluation, and test dependencies:
   ```powershell
   pip install -r requirements-ml.txt
   ```
3. Run the invariant guardrail tests before collecting/training:
   ```powershell
   pytest -v
   ```
4. Collect creator/post history legally via official YouTube Data API v3:
   ```powershell
   python scripts\fetch_youtube.py
   ```
5. Run the local Astra Decision Studio UI:
   ```powershell
   .\start_app.bat
   ```
   Or manually:
   ```powershell
   uvicorn spend_it_right.api:app --host 127.0.0.1 --port 8000
   ```

## Vercel Deployment (Production Link)

- `vercel.json` builds `frontend/` via Vite into `dist/` and routes `/api/*` to the FastAPI ASGI entrypoint `api/index.py` (using lightweight runtime deps in `requirements.txt`).
- Set `GEMINI_API_KEY` (and optional `GEMINI_MODEL=gemini-2.5-flash`) in Vercel Project Environment Variables.
