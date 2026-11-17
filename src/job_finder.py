

import os
import time
from pathlib import Path
from datetime import datetime, timedelta, timezone

import requests
from dotenv import load_dotenv

# Load credentials from the project root .env file
PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env", override=True)

ADZUNA_APP_ID = os.getenv("ADZUNA_APP_ID", "").strip()
ADZUNA_APP_KEY = os.getenv("ADZUNA_APP_KEY", "").strip()

API_URL = "https://api.adzuna.com/v1/api/jobs/in/search/1"


def find_recent_jobs(job_title, resume_skills=None, days=7):
    """Fetch recent India job listings and rank by resume skill overlap."""

    if not ADZUNA_APP_ID or not ADZUNA_APP_KEY:
        raise ValueError("Adzuna credentials are missing from .env.")

    if not job_title or not job_title.strip():
        return []

    params = {
        "app_id": ADZUNA_APP_ID,
        "app_key": ADZUNA_APP_KEY,
        "what": job_title.strip(),
        "results_per_page": 50,
        "sort_by": "date",
        "content-type": "application/json",
    }

    # Request jobs with automatic retries for temporary server errors
    response = None

    for attempt in range(3):
        try:
            response = requests.get(
                API_URL,
                params=params,
                timeout=30
            )

            if response.status_code in (502, 503, 504):
                if attempt < 2:
                    time.sleep(2 * (attempt + 1))
                    continue

            response.raise_for_status()
            break

        except requests.exceptions.RequestException:
            if attempt == 2:
                raise

            time.sleep(2 * (attempt + 1))

    if response is None:
        raise RuntimeError("Adzuna did not return a response.")

    data = response.json()

    # Calculate date range
    now = datetime.now(timezone.utc)
    cutoff = now - timedelta(days=days)

    # Normalize resume skills
    skills = {
        skill.strip().lower()
        for skill in (resume_skills or [])
        if isinstance(skill, str) and skill.strip()
    }

    jobs = []

    for job in data.get("results", []):
        created = job.get("created", "")

        try:
            posted = datetime.fromisoformat(
                created.replace("Z", "+00:00")
            )

            if posted.tzinfo is None:
                posted = posted.replace(tzinfo=timezone.utc)

        except (ValueError, TypeError):
            continue

        # Keep only jobs posted within the selected period
        if not cutoff <= posted <= now:
            continue

        title = job.get("title") or "Untitled role"
        company_data = job.get("company") or {}
        location_data = job.get("location") or {}
        description = job.get("description") or ""
        apply_url = job.get("redirect_url") or ""

        searchable_text = f"{title} {description}".lower()

        # Find matching resume skills
        matched_skills = sorted(
            skill for skill in skills
            if skill in searchable_text
        )

        match_score = (
            round(len(matched_skills) / len(skills) * 100)
            if skills else 0
        )

        jobs.append({
            "id": job.get("id"),
            "title": title,
            "company": company_data.get(
                "display_name", "Not provided"
            ),
            "location": location_data.get(
                "display_name", "Not provided"
            ),
            "posted": posted.strftime("%d %b %Y"),
            "description": description,
            "matched_skills": matched_skills,
            "match_score": match_score,
            "apply_url": apply_url,
            "source": "Adzuna",
        })

    # Highest skill overlap first
    jobs.sort(
        key=lambda item: (
            item["match_score"],
            item["posted"]
        ),
        reverse=True
    )

    return jobs
