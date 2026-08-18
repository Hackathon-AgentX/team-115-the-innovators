# Meeting Assistant AI

This Flask app turns a meeting transcript or lecture notes into:
- a concise meeting summary
- the main decisions made
- action items with potential owner and deadline hints

Quick run instructions

1. Create and activate a virtual environment (Windows PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2. Install dependencies and run:

```powershell
pip install -r requirements.txt
python app.py
# Open http://127.0.0.1:5000/ in your browser
```

3. Optional: provide IBM credentials for AI-powered summarization

```powershell
$env:IBM_API_KEY = "<your-ibm-api-key>"
$env:PROJECT_ID = "<your-project-id>"
$env:ML_URL = "https://us-south.ml.cloud.ibm.com"
$env:MODEL_ID = "ibm/granite-3-8b-instruct"
python app.py
```

Notes
- The frontend is in the `static/` folder.
- The backend entrypoint is `app.py`.
- If IBM credentials are missing, the app still runs in a heuristic fallback mode and extracts decisions and tasks from text without external AI calls.

Security note: secrets must be stored in environment variables and never committed to source control.

License: MIT
