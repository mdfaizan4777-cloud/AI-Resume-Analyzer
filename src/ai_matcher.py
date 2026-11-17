
import json
import os

from dotenv import load_dotenv
from google import genai

# Load the API key from the project's root .env file.
PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)
load_dotenv(os.path.join(PROJECT_ROOT, ".env"))

API_KEY = os.getenv("GEMINI_API_KEY")

# Skills used as a local fallback when the API is unavailable.
FALLBACK_SKILLS = {
    "python": [
        "Python", "OOP", "Data Structures", "SQL", "Git",
        "REST APIs", "Pandas", "NumPy", "Flask", "FastAPI",
        "Testing", "Debugging"
    ],
    "java": [
        "Java", "OOP", "Data Structures", "SQL", "Git",
        "REST APIs", "Testing", "Debugging", "JDBC", "Maven"
    ],
    "flutter": [
        "Flutter", "Dart", "OOP", "Git", "REST APIs",
        "Firebase", "Testing", "Debugging"
    ],
}


def generate_skill_profile(job_title):
    """Generate relevant skills for a job title using Gemini."""
    if not job_title or not job_title.strip():
        return None

    try:
        if not API_KEY:
            raise ValueError("Gemini API key is not configured.")

        client = genai.Client(api_key=API_KEY)

        prompt = f"""
        You are a software recruitment assistant.
        For this job title: {job_title!r}

        Return ONLY valid JSON in this exact format:
        {{
            "role": "normalized job title",
            "skills": ["skill 1", "skill 2"]
        }}

        Include 8 to 15 relevant technical skills for a fresher
        or junior candidate. Include relevant programming languages,
        libraries/frameworks, OOP, databases, APIs, Git, testing,
        and debugging where appropriate. Do not invent certifications
        or employer-specific requirements.
        """

        response = client.models.generate_content(
            model="gemini-3.8-flash",
            contents=prompt,
            config={
                "response_mime_type": "application/json"
            }
        )

        result = json.loads(response.text)
        skills = result.get("skills", [])

        if not isinstance(skills, list) or not skills:
            raise ValueError("The AI returned an invalid skill list.")

        return {
            "role": str(result.get("role", job_title)).strip(),
            "skills": [
                str(skill).strip()
                for skill in skills
                if isinstance(skill, str) and skill.strip()
            ],
            "source": "Gemini AI"
        }

    
    except Exception as error:
        print(f"Gemini API error: {type(error).__name__}: {error}")

        normalized_title = job_title.lower()

        for keyword, skills in FALLBACK_SKILLS.items():
            if keyword in normalized_title:
                return {
                    "role": job_title.strip(),
                    "skills": skills,
                    "source": "Local fallback"
                }

        return {
            "role": job_title.strip(),
            "skills": [],
            "source": f"Unavailable: {type(error).__name__}"
        }

