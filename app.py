import os
import io
import json
import joblib
import numpy as np
from typing import List, Optional
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel

load_dotenv()

from database.db import init_db, list_students, add_student, delete_student, log_admission, list_admissions
from services.ai_engine import (
    admission_assistant_reply,
    analyze_resume,
    recommend_careers,
    generate_learning_path,
    get_interview_questions,
    evaluate_interview_answer,
)
from ml.train_models import train_and_save

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ML_DIR = os.path.join(BASE_DIR, "ml")
DATA_DIR = os.path.join(BASE_DIR, "data")
STATIC_DIR = os.path.join(BASE_DIR, "static")

# Ensure DB and ML models exist on startup
init_db()
if not os.path.exists(os.path.join(ML_DIR, "performance_model.joblib")):
    train_and_save()

perf_model = joblib.load(os.path.join(ML_DIR, "performance_model.joblib"))
risk_model = joblib.load(os.path.join(ML_DIR, "risk_model.joblib"))

app = FastAPI(
    title="EduCareer AI — Education & Career Intelligence Platform",
    description="Unified AI platform for Smart Admissions, Student Management, Performance Prediction, Resume Analysis, Career Matching, Learning Roadmaps, and Interview Prep.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# Pydantic Schemas
class AdmissionRequest(BaseModel):
    applicant_name: Optional[str] = "Prospective Student"
    email: Optional[str] = "applicant@example.com"
    program: str = "B.Tech Computer Science & AI"
    question: str
    gpa: Optional[float] = None
    entrance_score: Optional[float] = None


class StudentCreate(BaseModel):
    roll_no: str
    name: str
    email: str
    department: str
    semester: int
    cgpa: float
    attendance: float
    skills: Optional[str] = ""


class PerformancePredictRequest(BaseModel):
    attendance_pct: float
    study_hours_weekly: float
    previous_gpa: float
    assignments_completed_pct: float
    extracurricular_score: int = 6
    backlogs: int = 0


class ResumeTextRequest(BaseModel):
    resume_text: str
    target_role: str = "Machine Learning Engineer"


class CareerRequest(BaseModel):
    skills: List[str]
    cgpa: float = 7.5
    interest_domain: Optional[str] = ""


class LearningPathRequest(BaseModel):
    target_role: str
    current_level: str = "Beginner"
    hours_per_week: int = 10


class InterviewEvalRequest(BaseModel):
    role: str
    question_id: int
    user_answer: str


# Routes
@app.get("/api/health")
def health_check():
    with open(os.path.join(ML_DIR, "model_metrics.json")) as f:
        metrics = json.load(f)
    return {
        "status": "healthy",
        "gemini_configured": bool(os.getenv("GEMINI_API_KEY", "").strip()),
        "ml_metrics": metrics,
    }


@app.get("/api/dashboard/summary")
def dashboard_summary():
    students = list_students()
    total = len(students)
    avg_cgpa = round(sum(s["cgpa"] for s in students) / max(total, 1), 2)
    avg_att = round(sum(s["attendance"] for s in students) / max(total, 1), 1)
    at_risk = sum(1 for s in students if s["status"] == "At-Risk")
    with open(os.path.join(ML_DIR, "model_metrics.json")) as f:
        metrics = json.load(f)
    return {
        "total_students": total,
        "average_cgpa": avg_cgpa,
        "average_attendance": avg_att,
        "at_risk_count": at_risk,
        "ml_metrics": metrics,
    }


# 1. AI Admission Assistant
@app.post("/api/admissions/assist")
def api_admissions_assist(req: AdmissionRequest):
    result = admission_assistant_reply(req.question, req.gpa, req.entrance_score, req.program)
    if req.gpa is not None and req.entrance_score is not None:
        log_admission(
            {
                "applicant_name": req.applicant_name or "Applicant",
                "email": req.email or "applicant@example.com",
                "program": req.program,
                "gpa_or_pct": req.gpa,
                "entrance_score": req.entrance_score,
                "decision": result["eligibility_status"] or "Reviewed",
                "notes": result["scholarship_tier"],
            }
        )
    result["recent_applications"] = list_admissions()
    return result


# 2. Smart Student Management
@app.get("/api/students")
def api_get_students():
    return {"students": list_students()}


@app.post("/api/students")
def api_create_student(student: StudentCreate):
    try:
        created = add_student(student.model_dump())
        return {"student": created}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.delete("/api/students/{student_id}")
def api_delete_student(student_id: int):
    if not delete_student(student_id):
        raise HTTPException(status_code=404, detail="Student not found")
    return {"deleted": True}


# 3. Student Performance Prediction
@app.post("/api/predict/performance")
def api_predict_performance(req: PerformancePredictRequest):
    features = np.array(
        [[
            req.attendance_pct,
            req.study_hours_weekly,
            req.previous_gpa,
            req.assignments_completed_pct,
            req.extracurricular_score,
            req.backlogs,
        ]]
    )
    pred_cgpa = round(float(np.clip(perf_model.predict(features)[0], 4.0, 10.0)), 2)
    risk_prob = round(float(risk_model.predict_proba(features)[0][1]) * 100, 1)
    risk_label = "High Risk" if risk_prob >= 60 else ("Moderate Watch" if risk_prob >= 30 else "On-Track")

    recommendations = []
    if req.attendance_pct < 75:
        recommendations.append("Increase lecture attendance above 80% to boost predicted CGPA by +0.35 points.")
    if req.study_hours_weekly < 12:
        recommendations.append("Adopt a structured 15+ hrs/week study schedule with weekly revision blocks.")
    if req.backlogs > 0:
        recommendations.append("Prioritize clearing pending backlogs via faculty mentorship sessions.")
    if not recommendations:
        recommendations.append("Maintain strong academic momentum and consider undergraduate research or capstone leadership.")

    return {
        "predicted_cgpa": pred_cgpa,
        "at_risk_probability": risk_prob,
        "risk_status": risk_label,
        "recommendations": recommendations,
    }


# 4. AI Resume Analyzer
@app.post("/api/resume/analyze")
def api_analyze_resume(req: ResumeTextRequest):
    if len(req.resume_text.strip()) < 20:
        raise HTTPException(status_code=400, detail="Please provide at least 20 characters of resume text.")
    return analyze_resume(req.resume_text, req.target_role)


@app.post("/api/resume/upload")
async def api_upload_resume(file: UploadFile = File(...), target_role: str = Form("Machine Learning Engineer")):
    raw = await file.read()
    filename = (file.filename or "").lower()
    text = ""
    if filename.endswith(".pdf"):
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(raw))
        text = "\n".join(page.extract_text() or "" for page in reader.pages)
    elif filename.endswith(".docx"):
        import docx
        doc = docx.Document(io.BytesIO(raw))
        text = "\n".join(p.text for p in doc.paragraphs)
    else:
        text = raw.decode("utf-8", errors="ignore")

    if len(text.strip()) < 20:
        raise HTTPException(status_code=400, detail="Could not extract readable text from file.")
    return analyze_resume(text, target_role)


# 5. Career Recommendation Engine
@app.get("/api/careers/catalog")
def api_career_catalog():
    with open(os.path.join(DATA_DIR, "career_roles.json")) as f:
        return {"roles": json.load(f)}


@app.post("/api/careers/recommend")
def api_recommend_careers(req: CareerRequest):
    return {"recommendations": recommend_careers(req.skills, req.cgpa, req.interest_domain or "")}


# 6. Personalized Learning Path Generator
@app.post("/api/learning-path/generate")
def api_learning_path(req: LearningPathRequest):
    return generate_learning_path(req.target_role, req.current_level, req.hours_per_week)


# 7. AI Interview Preparation Assistant
@app.get("/api/interview/questions")
def api_interview_questions(role: str = "Machine Learning Engineer"):
    return {"role": role, "questions": get_interview_questions(role)}


@app.post("/api/interview/evaluate")
def api_interview_evaluate(req: InterviewEvalRequest):
    if not req.user_answer.strip():
        raise HTTPException(status_code=400, detail="Answer cannot be empty.")
    return evaluate_interview_answer(req.role, req.question_id, req.user_answer)


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/")
def serve_frontend():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("APP_PORT", "8000"))
    uvicorn.run("app:app", host="0.0.0.0", port=port, reload=True)
