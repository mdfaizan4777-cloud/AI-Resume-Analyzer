
import json
import os
import re

from dotenv import load_dotenv
from google import genai


# ==========================================
# 1. CONFIGURATION
# ==========================================

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

load_dotenv(os.path.join(PROJECT_ROOT, ".env"))

API_KEY = os.getenv("GEMINI_API_KEY")
MODEL_NAME = "gemini-3.5-flash-lite"


def get_gemini_client():
    if not API_KEY:
        raise ValueError("Gemini API key is not configured.")

    return genai.Client(api_key=API_KEY)


# ==========================================
# 2. LOCAL SKILL DICTIONARY
# Skills are detected only when mentioned
# in the actual resume text.
# ==========================================

SKILL_ALIASES = {
    "Python": ["python"],
    "Java": ["java"],
    "C++": ["c++"],
    "C": ["programming in c", "c language"],
    "JavaScript": ["javascript", "js"],
    "Dart": ["dart"],
    "Flutter": ["flutter"],
    "SQL": ["sql"],
    "MySQL": ["mysql"],
    "PostgreSQL": ["postgresql", "postgres"],
    "MongoDB": ["mongodb"],
    "SQLite": ["sqlite"],
    "Firebase": ["firebase"],
    "HTML": ["html"],
    "CSS": ["css"],
    "React": ["react", "react.js"],
    "Node.js": ["node.js", "nodejs"],
    "Django": ["django"],
    "Flask": ["flask"],
    "FastAPI": ["fastapi"],
    "Spring Boot": ["spring boot"],
    "Pandas": ["pandas"],
    "NumPy": ["numpy"],
    "Matplotlib": ["matplotlib"],
    "Scikit-learn": ["scikit-learn", "sklearn"],
    "TensorFlow": ["tensorflow"],
    "PyTorch": ["pytorch"],
    "Machine Learning": ["machine learning", "ml"],
    "Deep Learning": ["deep learning"],
    "Generative AI": ["generative ai", "genai"],
    "LangChain": ["langchain"],
    "LangGraph": ["langgraph"],
    "RAG": ["retrieval augmented generation", "rag"],
    "LLM": ["large language model", "llm"],
    "OpenAI API": ["openai api"],
    "Gemini API": ["gemini api"],
    "REST APIs": ["rest api", "restful api", "rest apis"],
    "Git": ["git"],
    "GitHub": ["github"],
    "Docker": ["docker"],
    "AWS": ["aws", "amazon web services"],
    "Azure": ["microsoft azure", "azure"],
    "Linux": ["linux"],
    "Streamlit": ["streamlit"],
    "Power BI": ["power bi"],
    "Excel": ["microsoft excel", "excel"],
    "Tableau": ["tableau"],
    "OOP": ["object oriented programming", "oops", "oop"],
    "Data Structures": ["data structures"],
    "Algorithms": ["algorithms"],
    "DBMS": ["dbms", "database management system"],
    "Operating Systems": ["operating systems", "os concepts"],
    "Computer Networks": ["computer networks"],
    "JDBC": ["jdbc"],
    "Maven": ["maven"],
    "Selenium": ["selenium"],
    "PyTest": ["pytest"],
    "Jupyter Notebook": ["jupyter notebook", "jupyter"],
    "Postman": ["postman"],
    "VS Code": ["visual studio code", "vs code"],
    "Android Studio": ["android studio"],
    "Agile": ["agile"],
    "Problem Solving": ["problem solving"],
}


# ==========================================
# 3. ROLE SKILL PROFILES
# Used when Gemini is unavailable.
# ==========================================

ROLE_PROFILES = {
    "Python Developer": [
        "Python", "OOP", "SQL", "Git", "REST APIs",
        "Flask", "Django", "FastAPI", "Testing"
    ],

    "Java Developer": [
        "Java", "OOP", "SQL", "JDBC", "Spring Boot",
        "Maven", "Git", "REST APIs"
    ],

    "Flutter Developer": [
        "Flutter", "Dart", "Firebase", "Git",
        "REST APIs", "OOP", "Android Studio"
    ],

    "AI Engineer": [
        "Python", "Machine Learning", "Deep Learning",
        "Generative AI", "LLM", "RAG", "LangChain",
        "SQL", "Git"
    ],

    "Machine Learning Engineer": [
        "Python", "Machine Learning", "Deep Learning",
        "Scikit-learn", "TensorFlow", "Pandas",
        "NumPy", "SQL"
    ],

    "Data Analyst": [
        "Python", "SQL", "Pandas", "NumPy",
        "Excel", "Power BI", "Tableau", "Matplotlib"
    ],

    "Backend Developer": [
        "Python", "Java", "SQL", "REST APIs",
        "Git", "Django", "Flask", "Spring Boot"
    ],

    "Generative AI Developer": [
        "Python", "Generative AI", "LLM", "RAG",
        "LangChain", "LangGraph", "OpenAI API",
        "Gemini API"
    ],

    "Web Developer": [
        "HTML", "CSS", "JavaScript", "React",
        "Node.js", "Git", "REST APIs", "SQL"
    ],

    "Database Developer": [
        "SQL", "MySQL", "PostgreSQL", "MongoDB",
        "SQLite", "DBMS", "Python"
    ],
}


# ==========================================
# 4. LOCAL SKILL EXTRACTION
# ==========================================

def extract_skills_locally(resume_text):

    if not resume_text:
        return []

    text = resume_text.lower()
    detected_skills = []

    for skill, aliases in SKILL_ALIASES.items():

        for alias in aliases:

            pattern = r"(?<!\w)" + re.escape(alias) + r"(?!\w)"

            if re.search(pattern, text):
                detected_skills.append(skill)
                break

    return list(dict.fromkeys(detected_skills))


# ==========================================
# 5. GEMINI SKILL EXTRACTION
# ==========================================

def extract_resume_skills(resume_text):

    if not resume_text or not resume_text.strip():
        return []

    try:

        client = get_gemini_client()

        prompt = f"""
You are an expert technical recruiter.

Extract technical skills explicitly mentioned or
demonstrated in this resume.

Do not invent skills.
Do not assume skills based on job titles.
Avoid duplicates.

Resume:
{resume_text[:20000]}

Return only JSON:

{{
    "skills": ["Python", "SQL", "Flutter"]
}}
"""

        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=prompt,
            config={"response_mime_type": "application/json"}
        )

        result = json.loads(response.text)

        skills = result.get("skills", [])

        if not isinstance(skills, list):
            raise ValueError("Invalid Gemini skills response.")

        clean_skills = [
            skill.strip()
            for skill in skills
            if isinstance(skill, str) and skill.strip()
        ]

        if not clean_skills:
            raise ValueError("Gemini returned no skills.")

        print("Skills extracted using Gemini AI.")

        return list(dict.fromkeys(clean_skills))

    except Exception as error:

        print("Gemini skill extraction failed:", error)
        print("Using local Python skill extraction.")

        skills = extract_skills_locally(resume_text)

        print("Locally detected skills:", skills)

        return skills


# ==========================================
# 6. GENERATE SKILL PROFILE FOR JOB TITLE
# ==========================================

def generate_skill_profile(job_title):

    if not job_title or not job_title.strip():
        return None

    try:

        client = get_gemini_client()

        prompt = f"""
You are an expert technical recruiter.

Generate 8 to 15 relevant technical skills for
this entry-level job role:

{job_title}

Return only JSON:

{{
    "role": "{job_title}",
    "skills": ["Python", "SQL", "Git"]
}}
"""

        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=prompt,
            config={"response_mime_type": "application/json"}
        )

        result = json.loads(response.text)

        skills = result.get("skills", [])

        if not isinstance(skills, list) or not skills:
            raise ValueError("Invalid skill profile.")

        clean_skills = list(dict.fromkeys(
            skill.strip()
            for skill in skills
            if isinstance(skill, str) and skill.strip()
        ))

        if not clean_skills:
            raise ValueError("No valid skills.")

        return {
            "role": str(result.get("role", job_title)).strip(),
            "skills": clean_skills,
            "source": "Gemini AI"
        }

    except Exception as error:

        print("Gemini skill profile error:", error)

        normalized_title = job_title.lower()

        for role, skills in ROLE_PROFILES.items():

            if role.lower() in normalized_title:
                return {
                    "role": job_title.strip(),
                    "skills": skills,
                    "source": "Local fallback"
                }

        print("No matching local role profile found.")

        return None


# ==========================================
# 7. LOCAL JOB ROLE RECOMMENDATIONS
# ==========================================

def recommend_roles_locally(resume_skills):

    if not resume_skills:
        return []

    candidate_skills = {
        skill.strip().lower()
        for skill in resume_skills
        if isinstance(skill, str) and skill.strip()
    }

    recommendations = []

    for role, required_skills in ROLE_PROFILES.items():

        matched = [
            skill for skill in required_skills
            if skill.lower() in candidate_skills
        ]

        # Only recommend roles with at least
        # two matching skills.
        if len(matched) < 2:
            continue

        missing = [
            skill for skill in required_skills
            if skill.lower() not in candidate_skills
        ]

        score = round(
            len(matched) / len(required_skills) * 100
        )

        recommendations.append({
            "Job Role": role,
            "Skill Coverage (%)": score,
            "Matching Skills": ", ".join(matched),
            "Skills Not Detected": ", ".join(missing)
        })

    return sorted(
        recommendations,
        key=lambda item: item["Skill Coverage (%)"],
        reverse=True
    )[:5]


# ==========================================
# 8. GEMINI JOB ROLE RECOMMENDATIONS
# ==========================================

def generate_role_recommendations(resume_text, resume_skills):

    if not resume_text or not resume_skills:
        return recommend_roles_locally(resume_skills)

    candidate_skills = {
        skill.strip().lower()
        for skill in resume_skills
        if isinstance(skill, str) and skill.strip()
    }

    try:

        client = get_gemini_client()

        prompt = f"""
You are an expert technical recruiter.

Recommend exactly 5 realistic entry-level or junior
job roles based on this candidate's actual skills.

Resume:
{resume_text[:12000]}

Detected skills:
{json.dumps(resume_skills)}

Return only JSON:

{{
    "recommendations": [
        {{
            "job_role": "Python Developer",
            "required_skills": [
                "Python",
                "SQL",
                "Git",
                "OOP"
            ]
        }}
    ]
}}

Rules:
- Recommend junior-level roles only.
- Recommend relevant technical positions.
- Return distinct job roles.
- Do not invent candidate skills.
- Include 8 to 15 required skills per role.
"""

        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=prompt,
            config={"response_mime_type": "application/json"}
        )

        result = json.loads(response.text)

        ai_recommendations = result.get("recommendations", [])

        if not isinstance(ai_recommendations, list):
            raise ValueError("Invalid recommendation format.")

        recommendations = []
        seen_roles = set()

        for item in ai_recommendations:

            if not isinstance(item, dict):
                continue

            role = str(item.get("job_role", "")).strip()
            required_skills = item.get("required_skills", [])

            if not role or not isinstance(required_skills, list):
                continue

            if role.lower() in seen_roles:
                continue

            required_skills = list(dict.fromkeys(
                skill.strip()
                for skill in required_skills
                if isinstance(skill, str) and skill.strip()
            ))

            if not required_skills:
                continue

            seen_roles.add(role.lower())

            matched = [
                skill for skill in required_skills
                if skill.lower() in candidate_skills
            ]

            missing = [
                skill for skill in required_skills
                if skill.lower() not in candidate_skills
            ]

            score = round(
                len(matched) / len(required_skills) * 100
            )

            recommendations.append({
                "Job Role": role,
                "Skill Coverage (%)": score,
                "Matching Skills": ", ".join(matched),
                "Skills Not Detected": ", ".join(missing)
            })

        if not recommendations:
            raise ValueError("No valid recommendations returned.")

        print("Job roles generated using Gemini AI.")

        return sorted(
            recommendations,
            key=lambda item: item["Skill Coverage (%)"],
            reverse=True
        )[:5]

    except Exception as error:

        print("Gemini recommendation error:", error)
        print("Switching to local Python recommendations.")

        fallback = recommend_roles_locally(resume_skills)

        print("Local recommendations generated:", len(fallback))

        return fallback
