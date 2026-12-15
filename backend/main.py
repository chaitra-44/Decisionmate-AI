from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from typing import Optional
from coordinator import run_verdict_pipeline
from schemas import VerdictResponse
from data_processor import process_uploaded_file  # <-- Pulls Member 3's file parser automatically

app = FastAPI(title="VERDICT AI Backend", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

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
            # Calls Member 3's function whenever a user uploads a file
            file_summary = process_uploaded_file(raw_bytes, file.filename)
            extracted_data = f"{extracted_data}\n\n--- UPLOADED FILE ({file.filename}) ---\n{file_summary}"

        return await run_verdict_pipeline(problem, extracted_data)

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Agent orchestration error: {str(e)}")