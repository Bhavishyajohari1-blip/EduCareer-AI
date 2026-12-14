import os
import sqlite3
from typing import List, Dict, Any

DB_PATH = os.path.join(os.path.dirname(__file__), "educareer.db")


def get_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS students (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            roll_no TEXT UNIQUE NOT NULL,
            name TEXT NOT NULL,
            email TEXT NOT NULL,
            department TEXT NOT NULL,
            semester INTEGER NOT NULL,
            cgpa REAL NOT NULL,
            attendance REAL NOT NULL,
            skills TEXT DEFAULT '',
            status TEXT DEFAULT 'Active'
        )
        """
    )
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS admissions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            applicant_name TEXT NOT NULL,
            email TEXT NOT NULL,
            program TEXT NOT NULL,
            gpa_or_pct REAL NOT NULL,
            entrance_score REAL NOT NULL,
            decision TEXT NOT NULL,
            notes TEXT DEFAULT ''
        )
        """
    )
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS learning_progress (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            target_role TEXT NOT NULL,
            week_num INTEGER NOT NULL,
            topic TEXT NOT NULL,
            completed INTEGER DEFAULT 0
        )
        """
    )
    conn.commit()

    # Seed initial students if table is empty
    count = cur.execute("SELECT COUNT(*) FROM students").fetchone()[0]
    if count == 0:
        seed_students = [
            ("CS202601", "Aarav Sharma", "aarav.sharma@univ.edu", "Computer Science & AI", 6, 8.75, 91.5, "Python, Machine Learning, FastAPI, SQL", "Active"),
            ("CS202602", "Priya Nair", "priya.nair@univ.edu", "Data Science", 6, 9.12, 95.0, "Python, Pandas, TensorFlow, Power BI", "Active"),
            ("EC202603", "Rohan Verma", "rohan.verma@univ.edu", "Electronics & Comm.", 4, 6.20, 66.5, "C++, Embedded Systems, IoT", "At-Risk"),
            ("IT202604", "Ananya Gupta", "ananya.gupta@univ.edu", "Information Technology", 6, 8.10, 84.0, "React, Node.js, TypeScript, Docker", "Active"),
            ("ME202605", "Kabir Khan", "kabir.khan@univ.edu", "Mechanical Engineering", 4, 7.35, 79.0, "CAD, Python, Data Analysis", "Active"),
            ("CS202606", "Sneha Patel", "sneha.patel@univ.edu", "Computer Science & AI", 8, 8.95, 92.0, "PyTorch, NLP, AWS, Kubernetes", "Placed"),
        ]
        cur.executemany(
            "INSERT INTO students (roll_no, name, email, department, semester, cgpa, attendance, skills, status) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            seed_students,
        )
        conn.commit()
    conn.close()


def list_students() -> List[Dict[str, Any]]:
    conn = get_connection()
    rows = conn.execute("SELECT * FROM students ORDER BY id DESC").fetchall()
    conn.close()
    return [dict(r) for r in rows]


def add_student(data: Dict[str, Any]) -> Dict[str, Any]:
    conn = get_connection()
    cur = conn.cursor()
    status = "At-Risk" if (data["cgpa"] < 6.5 or data["attendance"] < 70) else data.get("status", "Active")
    cur.execute(
        "INSERT INTO students (roll_no, name, email, department, semester, cgpa, attendance, skills, status) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            data["roll_no"],
            data["name"],
            data["email"],
            data["department"],
            data["semester"],
            data["cgpa"],
            data["attendance"],
            data.get("skills", ""),
            status,
        ),
    )
    conn.commit()
    new_id = cur.lastrowid
    row = conn.execute("SELECT * FROM students WHERE id = ?", (new_id,)).fetchone()
    conn.close()
    return dict(row)


def delete_student(student_id: int) -> bool:
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("DELETE FROM students WHERE id = ?", (student_id,))
    deleted = cur.rowcount > 0
    conn.commit()
    conn.close()
    return deleted


def log_admission(data: Dict[str, Any]) -> Dict[str, Any]:
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        "INSERT INTO admissions (applicant_name, email, program, gpa_or_pct, entrance_score, decision, notes) VALUES (?, ?, ?, ?, ?, ?, ?)",
        (
            data["applicant_name"],
            data["email"],
            data["program"],
            data["gpa_or_pct"],
            data["entrance_score"],
            data["decision"],
            data.get("notes", ""),
        ),
    )
    conn.commit()
    new_id = cur.lastrowid
    row = conn.execute("SELECT * FROM admissions WHERE id = ?", (new_id,)).fetchone()
    conn.close()
    return dict(row)


def list_admissions() -> List[Dict[str, Any]]:
    conn = get_connection()
    rows = conn.execute("SELECT * FROM admissions ORDER BY id DESC LIMIT 15").fetchall()
    conn.close()
    return [dict(r) for r in rows]
