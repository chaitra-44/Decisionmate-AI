from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from typing import Optional
import io
import pandas as pd
from coordinator import run_verdict_pipeline
from schemas import VerdictResponse

app = FastAPI(title="VERDICT AI Backend", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

def default_extract_data(file_bytes: bytes, filename: str) -> str:
    if filename.endswith(".csv"):
        df = pd.read_csv(io.BytesIO(file_bytes))
        return f"CSV Summary ({len(df)} rows):\nColumns: {list(df.columns)}\nStats:\n{df.describe().to_string()}\nSample:\n{df.head(10).to_string()}"
    return file_bytes.decode("utf-8", errors="ignore")[:8000]

@app.get("/health")
def health_check():
    return {"status": "online", "service": "VERDICT AI Coordinator"}

@app.post("/api/analyze", response_model=VerdictResponse)
async def analyze_problem(
    problem: str = Form(...),
    context_text: Optional[str] = Form(""),
    file: Optional[UploadFile] = File(None)
):
    if not problem.strip():
        raise HTTPException(status_code=400, detail="Problem statement cannot be empty.")

    try:
        extracted_data = context_text or "No additional text provided."
        if file:
            raw_bytes = await file.read()
            file_summary = default_extract_data(raw_bytes, file.filename)
            extracted_data = f"{extracted_data}\n\n--- UPLOADED FILE ({file.filename}) ---\n{file_summary}"

        return await run_verdict_pipeline(problem, extracted_data)

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Agent orchestration error: {str(e)}")