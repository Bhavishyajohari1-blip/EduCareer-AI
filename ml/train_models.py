import os
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error, accuracy_score

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
ML_DIR = os.path.dirname(__file__)


def generate_student_dataset(n_samples: int = 600, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    attendance_pct = np.clip(rng.normal(82, 12, n_samples), 45, 100)
    study_hours_weekly = np.clip(rng.normal(16, 6, n_samples), 2, 40)
    previous_gpa = np.clip(rng.normal(7.4, 1.3, n_samples), 4.0, 10.0)
    assignments_completed_pct = np.clip(rng.normal(84, 14, n_samples), 30, 100)
    extracurricular_score = rng.integers(1, 11, n_samples)
    backlogs = np.clip(rng.poisson(0.6, n_samples), 0, 6)

    noise = rng.normal(0, 0.25, n_samples)
    final_cgpa = (
        0.42 * previous_gpa
        + 0.025 * attendance_pct
        + 0.045 * study_hours_weekly
        + 0.015 * assignments_completed_pct
        + 0.04 * extracurricular_score
        - 0.28 * backlogs
        + noise
    )
    final_cgpa = np.round(np.clip(final_cgpa, 4.0, 10.0), 2)

    # Risk label: 1 = At-Risk (CGPA < 6.5 or attendance < 70 or backlogs >= 2), 0 = On-Track
    at_risk = (
        (final_cgpa < 6.5) | (attendance_pct < 70) | (backlogs >= 2)
    ).astype(int)

    df = pd.DataFrame(
        {
            "attendance_pct": np.round(attendance_pct, 1),
            "study_hours_weekly": np.round(study_hours_weekly, 1),
            "previous_gpa": np.round(previous_gpa, 2),
            "assignments_completed_pct": np.round(assignments_completed_pct, 1),
            "extracurricular_score": extracurricular_score,
            "backlogs": backlogs,
            "final_cgpa": final_cgpa,
            "at_risk": at_risk,
        }
    )
    os.makedirs(DATA_DIR, exist_ok=True)
    df.to_csv(os.path.join(DATA_DIR, "student_performance.csv"), index=False)
    return df


def generate_career_catalog():
    roles = [
        {
            "role": "Machine Learning Engineer",
            "domain": "Artificial Intelligence & Data",
            "skills": ["python", "machine learning", "deep learning", "pytorch", "tensorflow", "sql", "scikit-learn", "docker", "mlops"],
            "min_cgpa": 7.2,
            "avg_salary": "$115,000 - $155,000 / ₹12 - 24 LPA",
            "growth": "+36% (Very High)",
            "description": "Designs, trains, and deploys scalable predictive and generative AI models into production systems."
        },
        {
            "role": "Full-Stack Software Engineer",
            "domain": "Software Engineering",
            "skills": ["javascript", "typescript", "react", "node.js", "python", "fastapi", "sql", "git", "rest api", "docker"],
            "min_cgpa": 6.8,
            "avg_salary": "$100,000 - $140,000 / ₹8 - 18 LPA",
            "growth": "+25% (High)",
            "description": "Builds end-to-end web applications, responsive user interfaces, and resilient backend microservices."
        },
        {
            "role": "Data Scientist & Analytics Specialist",
            "domain": "Artificial Intelligence & Data",
            "skills": ["python", "pandas", "numpy", "statistics", "sql", "tableau", "power bi", "machine learning", "data visualization"],
            "min_cgpa": 7.0,
            "avg_salary": "$105,000 - $145,000 / ₹10 - 20 LPA",
            "growth": "+35% (Very High)",
            "description": "Extracts actionable insights from complex datasets using statistical modeling, A/B testing, and ML."
        },
        {
            "role": "Cloud & DevOps Engineer",
            "domain": "Cloud & Infrastructure",
            "skills": ["aws", "azure", "docker", "kubernetes", "linux", "ci/cd", "terraform", "python", "networking"],
            "min_cgpa": 6.5,
            "avg_salary": "$110,000 - $148,000 / ₹9 - 19 LPA",
            "growth": "+28% (High)",
            "description": "Automates cloud infrastructure, CI/CD pipelines, container orchestration, and site reliability."
        },
        {
            "role": "Cybersecurity Analyst",
            "domain": "Security & Governance",
            "skills": ["network security", "linux", "penetration testing", "siem", "python", "cryptography", "incident response", "cloud security"],
            "min_cgpa": 6.8,
            "avg_salary": "$98,000 - $135,000 / ₹8 - 17 LPA",
            "growth": "+32% (Very High)",
            "description": "Protects enterprise infrastructure through threat hunting, vulnerability audits, and zero-trust defense."
        },
        {
            "role": "AI Product Manager",
            "domain": "Product & Strategy",
            "skills": ["product strategy", "agile", "data analysis", "ux research", "ai fundamentals", "sql", "roadmapping", "communication"],
            "min_cgpa": 7.0,
            "avg_salary": "$120,000 - $160,000 / ₹14 - 26 LPA",
            "growth": "+22% (High)",
            "description": "Bridges engineering, design, and business strategy to ship high-impact AI-driven user products."
        },
        {
            "role": "UI/UX & Frontend Architect",
            "domain": "Design & Frontend",
            "skills": ["figma", "html", "css", "javascript", "react", "accessibility", "design systems", "prototyping"],
            "min_cgpa": 6.5,
            "avg_salary": "$90,000 - $125,000 / ₹7 - 15 LPA",
            "growth": "+18% (Steady)",
            "description": "Crafts intuitive digital interfaces, accessible design systems, and interactive user journeys."
        },
        {
            "role": "Data Engineer",
            "domain": "Artificial Intelligence & Data",
            "skills": ["python", "sql", "apache spark", "etl", "airflow", "aws", "snowflake", "kafka", "data warehousing"],
            "min_cgpa": 7.0,
            "avg_salary": "$112,000 - $150,000 / ₹10 - 21 LPA",
            "growth": "+31% (Very High)",
            "description": "Architects high-throughput batch and streaming data pipelines powering analytics and AI platforms."
        }
    ]
    os.makedirs(DATA_DIR, exist_ok=True)
    with open(os.path.join(DATA_DIR, "career_roles.json"), "w") as f:
        json.dump(roles, f, indent=2)
    return roles


def train_and_save():
    df = generate_student_dataset()
    generate_career_catalog()

    features = [
        "attendance_pct",
        "study_hours_weekly",
        "previous_gpa",
        "assignments_completed_pct",
        "extracurricular_score",
        "backlogs",
    ]
    X = df[features]
    y_reg = df["final_cgpa"]
    y_clf = df["at_risk"]

    X_train, X_test, y_reg_train, y_reg_test, y_clf_train, y_clf_test = train_test_split(
        X, y_reg, y_clf, test_size=0.2, random_state=42
    )

    reg_model = RandomForestRegressor(n_estimators=150, max_depth=10, random_state=42)
    reg_model.fit(X_train, y_reg_train)
    reg_preds = reg_model.predict(X_test)

    clf_model = RandomForestClassifier(n_estimators=150, max_depth=8, random_state=42)
    clf_model.fit(X_train, y_clf_train)
    clf_preds = clf_model.predict(X_test)

    metrics = {
        "r2_score": round(float(r2_score(y_reg_test, reg_preds)), 4),
        "mae": round(float(mean_absolute_error(y_reg_test, reg_preds)), 4),
        "risk_accuracy": round(float(accuracy_score(y_clf_test, clf_preds)), 4),
        "feature_importances": dict(
            zip(features, [round(float(x), 4) for x in reg_model.feature_importances_])
        ),
        "n_samples": len(df),
    }

    joblib.dump(reg_model, os.path.join(ML_DIR, "performance_model.joblib"))
    joblib.dump(clf_model, os.path.join(ML_DIR, "risk_model.joblib"))
    with open(os.path.join(ML_DIR, "model_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    print("Models trained successfully:", metrics)
    return metrics


if __name__ == "__main__":
    train_and_save()
