import os
import re
import json
from typing import List, Dict, Any

try:
    from google import genai
except ImportError:
    genai = None

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")


def _get_gemini_client():
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if api_key and genai is not None:
        return genai.Client(api_key=api_key)
    return None


def _call_gemini(prompt: str) -> str | None:
    client = _get_gemini_client()
    if not client:
        return None
    try:
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
        )
        return response.text
    except Exception:
        return None


# 1. AI Admission Assistant
def admission_assistant_reply(question: str, gpa: float | None = None, entrance_score: float | None = None, program: str = "B.Tech Computer Science & AI") -> Dict[str, Any]:
    eligibility_status = None
    scholarship_tier = "Standard Tuition"
    if gpa is not None and entrance_score is not None:
        composite = 0.5 * (gpa * 10 if gpa <= 10 else gpa) + 0.5 * entrance_score
        if composite >= 85:
            eligibility_status = "Eligible - Fast-Track Merit Offer"
            scholarship_tier = "50% Merit Scholarship"
        elif composite >= 70:
            eligibility_status = "Eligible - Regular Admission"
            scholarship_tier = "20% Academic Grant"
        elif composite >= 55:
            eligibility_status = "Conditional / Counseling Round"
            scholarship_tier = "Standard Tuition"
        else:
            eligibility_status = "Below Direct Cutoff (Foundation Pathway Recommended)"

    gemini_prompt = (
        f"You are an expert University AI Admission Counselor. Answer the applicant concisely and helpfully.\n"
        f"Program of Interest: {program}\n"
        f"Applicant Query: {question}\n"
        f"Computed Eligibility: {eligibility_status or 'Not provided'} ({scholarship_tier}).\n"
        f"Provide clear next steps, required documents, and deadline guidance."
    )
    ai_text = _call_gemini(gemini_prompt)
    if not ai_text:
        q_lower = question.lower()
        if "document" in q_lower or "checklist" in q_lower:
            ai_text = (
                f"For **{program}**, prepare the following verified documents:\n"
                "1. Official High School / Undergraduate Transcripts\n"
                "2. National Entrance Scorecard (JEE / SAT / GATE / University Aptitude)\n"
                "3. Government Photo ID & Passport-size Photograph\n"
                "4. Statement of Purpose (SOP) & 1 Letter of Recommendation\n"
                "5. Category / Scholarship Certificate (if applicable)"
            )
        elif "fee" in q_lower or "scholarship" in q_lower or "tuition" in q_lower:
            ai_text = (
                f"Annual tuition for **{program}** is $4,800 (or ₹1,45,000/year). "
                f"Based on your profile, your scholarship tier is **{scholarship_tier}**. "
                "Merit scholarships are automatically applied upon document verification."
            )
        elif "deadline" in q_lower or "date" in q_lower or "when" in q_lower:
            ai_text = (
                "Admissions operate across three rolling cohorts:\n"
                "• Early Action Round: Closes May 15\n"
                "• Regular Decision Round: Closes July 10\n"
                "• Late / Spot Counseling: Closes August 18"
            )
        else:
            ai_text = (
                f"Welcome to the **{program}** Admissions Desk! "
                "Our curriculum blends core theoretical foundations with hands-on AI labs, industry capstones, and 94% placement assistance. "
                + (f"Your preliminary evaluation indicates: **{eligibility_status}** with **{scholarship_tier}**." if eligibility_status else "Enter your GPA/Percentage and Entrance Score on the left to check instant eligibility and scholarship tiers.")
            )

    return {
        "reply": ai_text,
        "eligibility_status": eligibility_status,
        "scholarship_tier": scholarship_tier,
        "mode": "Gemini AI" if _get_gemini_client() else "Hybrid Rule-NLP Engine",
    }


# 4. AI Resume Analyzer
def analyze_resume(resume_text: str, target_role: str) -> Dict[str, Any]:
    with open(os.path.join(DATA_DIR, "career_roles.json"), "r") as f:
        roles = json.load(f)

    role_obj = next((r for r in roles if r["role"].lower() == target_role.lower()), roles[0])
    required_skills = role_obj["skills"]

    text_lower = resume_text.lower()
    all_known_skills = sorted({s for r in roles for s in r["skills"]} | {
        "c++", "java", "go", "rust", "mongodb", "postgresql", "redis", "graphql",
        "nlp", "computer vision", "llm", "langchain", "fastapi", "flask", "django",
        "excel", "git", "github", "agile", "scrum", "communication", "leadership"
    })

    detected_skills = [s for s in all_known_skills if re.search(rf"\b{re.escape(s)}\b", text_lower)]
    matched_required = [s for s in required_skills if s in detected_skills]
    missing_skills = [s for s in required_skills if s not in detected_skills]

    skill_score = (len(matched_required) / max(len(required_skills), 1)) * 60
    has_metrics = bool(re.search(r"\d+%|\d+x|\$\d+|reduced|improved|increased|built|deployed", text_lower))
    length_bonus = 20 if len(resume_text.split()) >= 80 else 10
    impact_bonus = 20 if has_metrics else 8
    ats_score = min(98, round(skill_score + length_bonus + impact_bonus))

    suggestions = []
    if missing_skills:
        suggestions.append(f"Add hands-on projects or coursework demonstrating: {', '.join(missing_skills[:4])}.")
    if not has_metrics:
        suggestions.append("Quantify achievements with measurable impact (e.g., 'Reduced API latency by 35%' or 'Trained model achieving 92% accuracy').")
    if len(resume_text.split()) < 100:
        suggestions.append("Expand bullet points under Experience and Projects using the Action Verb + Task + Metric formula.")
    suggestions.append(f"Tailor your professional summary explicitly toward '{role_obj['role']}' keywords for higher ATS ranking.")

    ai_feedback = _call_gemini(
        f"Review this resume excerpt for a '{target_role}' role. ATS Score: {ats_score}/100. "
        f"Missing skills: {missing_skills}. Provide 3 concise, high-impact bullet improvements.\n\nResume:\n{resume_text[:2500]}"
    )

    return {
        "target_role": role_obj["role"],
        "ats_score": ats_score,
        "detected_skills": detected_skills,
        "matched_required_skills": matched_required,
        "missing_skills": missing_skills,
        "suggestions": suggestions,
        "ai_enhanced_review": ai_feedback,
    }


# 5. Career Recommendation Engine
def recommend_careers(skills: List[str], cgpa: float, interest_domain: str = "") -> List[Dict[str, Any]]:
    with open(os.path.join(DATA_DIR, "career_roles.json"), "r") as f:
        roles = json.load(f)

    user_skills = {s.strip().lower() for s in skills if s.strip()}
    ranked = []
    for r in roles:
        role_skills = set(r["skills"])
        overlap = user_skills & role_skills
        skill_ratio = len(overlap) / max(len(role_skills), 1)
        domain_bonus = 0.15 if interest_domain and interest_domain.lower() in r["domain"].lower() else 0.0
        cgpa_bonus = 0.10 if cgpa >= r["min_cgpa"] else -0.05
        match_pct = round(min(99, max(28, (skill_ratio * 0.75 + domain_bonus + cgpa_bonus) * 100)), 1)

        ranked.append(
            {
                "role": r["role"],
                "domain": r["domain"],
                "match_score": match_pct,
                "matched_skills": sorted(list(overlap)),
                "skill_gaps": sorted(list(role_skills - user_skills)),
                "avg_salary": r["avg_salary"],
                "growth": r["growth"],
                "description": r["description"],
            }
        )

    ranked.sort(key=lambda x: x["match_score"], reverse=True)
    return ranked[:5]


# 6. Personalized Learning Path Generator
def generate_learning_path(target_role: str, current_level: str = "Beginner", hours_per_week: int = 10) -> Dict[str, Any]:
    with open(os.path.join(DATA_DIR, "career_roles.json"), "r") as f:
        roles = json.load(f)
    role_obj = next((r for r in roles if r["role"].lower() == target_role.lower()), roles[0])
    skills = role_obj["skills"]

    pace_note = "accelerated" if hours_per_week >= 15 else "balanced"
    weeks = [
        {
            "week": 1,
            "title": f"Core Foundations & Environment Setup ({skills[0].title()})",
            "deliverable": f"Set up GitHub repository and build core {skills[0]} exercises.",
            "estimated_hours": hours_per_week,
        },
        {
            "week": 2,
            "title": f"Data Structures, APIs & {skills[1].title() if len(skills) > 1 else 'Core Tooling'}",
            "deliverable": f"Implement modular scripts integrating {skills[1] if len(skills) > 1 else skills[0]} workflows.",
            "estimated_hours": hours_per_week,
        },
        {
            "week": 3,
            "title": f"Applied Specialization: {skills[2].title() if len(skills) > 2 else 'Frameworks'}",
            "deliverable": f"Complete a guided mini-project using {skills[2] if len(skills) > 2 else skills[0]}.",
            "estimated_hours": hours_per_week,
        },
        {
            "week": 4,
            "title": f"Databases, Pipelines & {skills[3].title() if len(skills) > 3 else 'Storage'}",
            "deliverable": "Design schema, query optimization, and persistent storage layer.",
            "estimated_hours": hours_per_week,
        },
        {
            "week": 5,
            "title": f"Production Engineering with {skills[4].title() if len(skills) > 4 else 'Testing'}",
            "deliverable": "Add automated unit tests, logging, and error handling.",
            "estimated_hours": hours_per_week,
        },
        {
            "week": 6,
            "title": f"Cloud Deployment & {skills[5].title() if len(skills) > 5 else 'CI/CD'}",
            "deliverable": "Containerize application and configure automated deployment pipeline.",
            "estimated_hours": hours_per_week,
        },
        {
            "week": 7,
            "title": f"End-to-End Capstone Build for {role_obj['role']}",
            "deliverable": "Architect and ship a portfolio-grade full-stack/ML capstone project.",
            "estimated_hours": hours_per_week + 2,
        },
        {
            "week": 8,
            "title": "Portfolio Polish, Resume Optimization & Mock Interviews",
            "deliverable": "Publish live demo, technical README, and pass 3 mock interview rounds.",
            "estimated_hours": hours_per_week,
        },
    ]
    return {
        "target_role": role_obj["role"],
        "level": current_level,
        "pace": pace_note,
        "total_weeks": 8,
        "roadmap": weeks,
    }


# 7. AI Interview Preparation Assistant
INTERVIEW_BANK = {
    "Machine Learning Engineer": [
        {
            "id": 1,
            "type": "Technical",
            "question": "How do you diagnose and resolve overfitting in a tree-based or neural model?",
            "keywords": ["regularization", "cross-validation", "dropout", "pruning", "max_depth", "more data", "early stopping", "validation"],
            "sample_answer": "I compare training vs. validation loss using k-fold cross-validation. To mitigate overfitting, I apply regularization (L1/L2 or dropout), constrain model complexity (e.g., max_depth or early stopping), perform feature selection, and augment training data."
        },
        {
            "id": 2,
            "type": "System Design",
            "question": "How would you monitor and handle data drift for a deployed ML model in production?",
            "keywords": ["psi", "kl divergence", "distribution", "retraining", "logging", "latency", "monitoring", "pipeline"],
            "sample_answer": "I log input feature distributions and prediction confidences in real time, computing Population Stability Index (PSI) or KL-divergence against training baselines. When drift exceeds thresholds, automated alerts trigger validation and scheduled retraining pipelines."
        },
        {
            "id": 3,
            "type": "Behavioral (STAR)",
            "question": "Tell me about a time a model performed well offline but struggled in real-world testing.",
            "keywords": ["situation", "task", "action", "result", "leakage", "distribution", "improved", "metric"],
            "sample_answer": "Situation: A churn model hit 0.91 AUC offline but underperformed in staging. Task: Identify the discrepancy. Action: Discovered subtle target leakage in a post-event timestamp feature, removed it, and retrained with time-based splits. Result: Production precision rose by 18%."
        }
    ],
    "Full-Stack Software Engineer": [
        {
            "id": 1,
            "type": "Technical",
            "question": "Explain the difference between REST and GraphQL, and when you would choose each.",
            "keywords": ["endpoints", "over-fetching", "under-fetching", "caching", "schema", "http", "single endpoint"],
            "sample_answer": "REST uses resource-oriented HTTP endpoints with built-in HTTP caching, ideal for standard CRUD microservices. GraphQL exposes a typed schema over a single endpoint so clients fetch exact nested fields, eliminating over-fetching on complex mobile/web views."
        },
        {
            "id": 2,
            "type": "Technical",
            "question": "How do you optimize a slow relational database query in production?",
            "keywords": ["index", "explain", "n+1", "pagination", "cache", "redis", "join", "query plan"],
            "sample_answer": "I inspect the execution plan using EXPLAIN ANALYZE, add composite indexes on high-selectivity filter/join columns, eliminate N+1 ORM queries via eager loading, enforce cursor pagination, and cache hot reads in Redis."
        },
        {
            "id": 3,
            "type": "Behavioral (STAR)",
            "question": "Describe a critical production bug you resolved under tight time pressure.",
            "keywords": ["logs", "rollback", "root cause", "test", "monitoring", "resolved", "team"],
            "sample_answer": "Situation: Checkout API latency spiked after a release. Task: Restore SLA quickly. Action: Checked APM traces, isolated an unindexed query, rolled back the release in 4 minutes, added the index and regression test. Result: 99.98% uptime maintained."
        }
    ]
}


def get_interview_questions(role: str) -> List[Dict[str, Any]]:
    return INTERVIEW_BANK.get(role, INTERVIEW_BANK["Machine Learning Engineer"])


def evaluate_interview_answer(role: str, question_id: int, user_answer: str) -> Dict[str, Any]:
    questions = get_interview_questions(role)
    q_obj = next((q for q in questions if q["id"] == question_id), questions[0])

    ans_lower = user_answer.lower()
    matched_kw = [kw for kw in q_obj["keywords"] if kw in ans_lower]
    kw_ratio = len(matched_kw) / max(len(q_obj["keywords"]), 1)
    word_count = len(user_answer.split())
    depth_score = min(35, int(word_count * 1.6))
    score = min(98, max(25, round(kw_ratio * 65 + depth_score)))

    ai_review = _call_gemini(
        f"Evaluate this candidate's interview answer for '{role}'.\n"
        f"Question: {q_obj['question']}\nCandidate Answer: {user_answer}\n"
        f"Give concise constructive feedback (2-3 sentences)."
    )

    feedback = ai_review or (
        f"Strong coverage of key concepts ({', '.join(matched_kw) if matched_kw else 'core structure'}). "
        + ("To push your score above 90, explicitly quantify outcomes and mention trade-offs." if score < 88 else "Clear, structured, and production-ready response!")
    )

    return {
        "score": score,
        "matched_concepts": matched_kw,
        "missing_concepts": [kw for kw in q_obj["keywords"] if kw not in matched_kw][:4],
        "feedback": feedback,
        "sample_answer": q_obj["sample_answer"],
    }
