
import sqlite3
import json
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent.parent / "resume_history.db"


def initialize_database():
    with sqlite3.connect(DB_PATH) as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS analysis_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                skill_coverage INTEGER NOT NULL,
                text_similarity INTEGER NOT NULL,
                resume_skills TEXT NOT NULL,
                matched_skills TEXT NOT NULL,
                missing_skills TEXT NOT NULL,
                recommendations TEXT NOT NULL
            )
        """)
        connection.commit()


def save_analysis(
    coverage,
    similarity,
    resume_skills,
    matched_skills,
    missing_skills,
    recommendations
):
    with sqlite3.connect(DB_PATH) as connection:
        connection.execute("""
            INSERT INTO analysis_history (
                skill_coverage,
                text_similarity,
                resume_skills,
                matched_skills,
                missing_skills,
                recommendations
            )
            VALUES (?, ?, ?, ?, ?, ?)
        """, (
            coverage,
            similarity,
            json.dumps(resume_skills),
            json.dumps(matched_skills),
            json.dumps(missing_skills),
            json.dumps(recommendations)
        ))
        connection.commit()


def get_analysis_history():
    with sqlite3.connect(DB_PATH) as connection:
        connection.row_factory = sqlite3.Row
        rows = connection.execute("""
            SELECT *
            FROM analysis_history
            ORDER BY id DESC
        """).fetchall()
        return [dict(row) for row in rows]



def delete_analysis(analysis_id):
    """Delete one analysis by its ID."""
    with sqlite3.connect(DB_PATH) as connection:
        connection.execute(
            "DELETE FROM analysis_history WHERE id = ?",
            (analysis_id,)
        )
        connection.commit()


def clear_analysis_history():
    """Delete all saved analyses."""
    with sqlite3.connect(DB_PATH) as connection:
        connection.execute("DELETE FROM analysis_history")
        connection.commit()
