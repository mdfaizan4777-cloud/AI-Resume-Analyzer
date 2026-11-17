import streamlit as st
import pymupdf
import re
import json
import pandas as pd

from io import BytesIO

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.ai_matcher import generate_skill_profile
from src.platform_search import get_platform_search_links

from src.database import (
    initialize_database,
    save_analysis,
    get_analysis_history,
    delete_analysis,
    clear_analysis_history,
)


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="AI Resume Analyzer & Job Matcher",
    page_icon="📄",
    layout="wide"
)

initialize_database()


# ==========================================
# CUSTOM DESIGN
# ==========================================

st.markdown("""
<style>
    .main-header {
        background: #172554;
        padding: 16px 20px;
        border-radius: 10px;
        color: white;
        margin: 0 0 12px 0;
    }

    .main-header h2 {
        color: white;
        font-size: 21px;
        margin: 0;
        line-height: 1.3;
    }

    .main-header p {
        color: #bfdbfe;
        margin: 4px 0 0 0;
        font-size: 12px;
    }

    .app-shell {
        border: 1px solid #e5e7eb;
        border-radius: 14px;
        padding: 12px;
        background: #ffffff;
    }

    .nav-panel {
        padding: 8px 4px 8px 2px;
    }

    .nav-panel h3 {
        font-size: 15px;
        margin: 0 0 12px 4px;
        color: #1f2937;
    }

    .content-panel {
        border: 1px solid #e5e7eb;
        border-radius: 10px;
        padding: 14px 16px;
        min-height: 170px;
        background: #ffffff;
    }

    div.stButton > button {
        border-radius: 8px;
        min-height: 38px;
        padding: 7px 12px;
    }

    div.stButton > button[kind="primary"] {
        background-color: #2563eb;
        border-color: #2563eb;
        color: white;
        font-weight: 600;
    }

    div.stButton > button[kind="primary"]:hover {
        background-color: #1d4ed8;
        border-color: #1d4ed8;
    }

    [data-testid="stFileUploader"] {
        margin-bottom: 8px;
    }

    @media (max-width: 700px) {
        .main-header {
            padding: 14px 16px;
        }

        .content-panel {
            padding: 12px;
        }
    }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="main-header">
    <h2>🧠 AI Resume Analyzer &amp; Job Matcher</h2>
    <p>Smart career assistance platform</p>
</div>
""", unsafe_allow_html=True)


# ==========================================
# CUSTOM NAVIGATION
# ==========================================

if "selected_page" not in st.session_state:
    st.session_state["selected_page"] = "Resume Analyzer"

left_col, right_col = st.columns([0.78, 2.22], gap="medium")

with left_col:
    st.markdown('<div class="nav-panel">', unsafe_allow_html=True)
    st.markdown("### NAVIGATION")

    pages = [
        "Resume Analyzer",
        "Analysis Results",
        "Download Analysis",
        "Job Search",
        "Analysis History",
    ]

    for option in pages:
        if st.button(
            option,
            key=f"navigation_{option}",
            type="primary" if st.session_state["selected_page"] == option else "secondary",
            use_container_width=True,
        ):
            st.session_state["selected_page"] = option
            st.rerun()

    st.markdown("</div>", unsafe_allow_html=True)

page = st.session_state["selected_page"]


# ==========================================
# SKILL ALIASES
# ==========================================

SKILL_ALIASES = {
    "Python": ["python"],
    "Java": ["java"],
    "Dart": ["dart"],
    "C": ["c programming", "language c"],
    "Flutter": ["flutter"],
    "SQL": ["sql", "mysql", "sqlite", "postgresql"],
    "Git": ["git", "github"],
    "REST APIs": ["rest api", "rest apis", "restful api"],
    "Firebase": ["firebase", "firestore"],
    "OOP": [
        "oop",
        "object-oriented programming",
        "object oriented programming"
    ],
    "Data Structures": ["data structures", "data structure", "dsa"],
    "Debugging": ["debugging", "debug"],
    "Testing": ["testing", "unit testing", "pytest"],
    "HTML": ["html"],
    "CSS": ["css"],
    "JavaScript": ["javascript"],
    "Pandas": ["pandas"],
    "NumPy": ["numpy"],
    "Machine Learning": ["machine learning", "scikit-learn"],
    "FastAPI": ["fastapi"],
    "Flask": ["flask"],
    "Docker": ["docker"],
    "Linux": ["linux"],
    "Spring Boot": ["spring boot", "springboot"],
    "JDBC": ["jdbc", "java database connectivity"],
    "Maven": ["maven"],
    "React": ["react", "react.js", "reactjs"],
    "Excel": ["excel", "microsoft excel", "ms excel"],
    "Data Visualization": [
        "data visualization",
        "data visualisation",
        "matplotlib",
        "seaborn",
        "power bi",
        "tableau"
    ],
    "Statistics": ["statistics", "statistical analysis"],
}


# ==========================================
# JOB ROLE PROFILES
# ==========================================

JOB_ROLES = {
    "Python Developer": [
        "Python", "OOP", "Data Structures", "SQL", "Git",
        "REST APIs", "Pandas", "NumPy", "Flask", "FastAPI",
        "Testing", "Debugging", "Docker", "Linux"
    ],

    "Java Developer": [
        "Java", "OOP", "Data Structures", "SQL", "Git",
        "REST APIs", "Testing", "Debugging", "Spring Boot",
        "JDBC", "Maven", "Linux"
    ],

    "Flutter Developer": [
        "Flutter", "Dart", "OOP", "Git", "REST APIs",
        "Firebase", "SQL", "Testing", "Debugging"
    ],

    "Backend Developer": [
        "Python", "Java", "OOP", "SQL", "Git", "REST APIs",
        "FastAPI", "Flask", "Spring Boot", "Docker",
        "Linux", "Testing", "Debugging"
    ],

    "Data Analyst": [
        "Python", "SQL", "Pandas", "NumPy", "Excel",
        "Data Visualization", "Statistics"
    ],

    "Frontend Developer": [
        "HTML", "CSS", "JavaScript", "React", "Git",
        "REST APIs", "Testing", "Debugging"
    ],

    "Machine Learning Engineer": [
        "Python", "OOP", "Data Structures", "Pandas",
        "NumPy", "Machine Learning", "SQL", "Git", "Testing"
    ],
}


# ==========================================
# HELPER FUNCTIONS
# ==========================================

def extract_text(pdf_bytes):
    """Extract selectable text from a PDF resume."""

    with pymupdf.open(
        stream=BytesIO(pdf_bytes),
        filetype="pdf"
    ) as document:
        return "\n".join(
            page.get_text("text")
            for page in document
        ).strip()


def detect_skills(text):
    """Detect supported skills."""

    found = []
    normalized_text = text.lower()

    for skill, aliases in SKILL_ALIASES.items():
        for alias in aliases:
            pattern = (
                r"(?<![a-z0-9+#])"
                + re.escape(alias)
                + r"(?![a-z0-9+#])"
            )

            if re.search(pattern, normalized_text):
                found.append(skill)
                break

    return sorted(found)


def calculate_similarity(resume_text, job_description):
    """Calculate TF-IDF cosine similarity."""

    if not resume_text.strip() or not job_description.strip():
        return 0

    try:
        vectorizer = TfidfVectorizer(stop_words="english")

        vectors = vectorizer.fit_transform([
            resume_text,
            job_description
        ])

        score = cosine_similarity(
            vectors[0:1],
            vectors[1:2]
        )[0][0]

        return round(float(score) * 100)

    except ValueError:
        return 0


def recommend_roles(resume_skills):
    """Recommend roles based on detected skills."""

    recommendations = []
    candidate_skills = set(resume_skills)

    for role, required_skills in JOB_ROLES.items():

        required = set(required_skills)
        matched = sorted(candidate_skills & required)
        missing = sorted(required - candidate_skills)

        score = (
            round(len(matched) / len(required) * 100)
            if required else 0
        )

        recommendations.append({
            "Job Role": role,
            "Skill Coverage (%)": score,
            "Matching Skills": ", ".join(matched),
            "Skills Not Detected": ", ".join(missing),
        })

    return sorted(
        recommendations,
        key=lambda item: item["Skill Coverage (%)"],
        reverse=True
    )


def find_job_role(user_input):
    normalized_input = " ".join(user_input.lower().split())

    for role in JOB_ROLES:
        if normalized_input == role.lower():
            return role

    return None


# ==========================================
# SESSION STATE
# ==========================================

if "latest_analysis" not in st.session_state:
    st.session_state["latest_analysis"] = None

if "job_role_input" not in st.session_state:
    st.session_state["job_role_input"] = ""


with right_col:
    
    # ==========================================
    # PAGE 1: RESUME ANALYZER
    # ==========================================

    if page == "Resume Analyzer":

        # Read previously uploaded resume before rendering
        # the recommendation section.

        resume_file = st.session_state.get("resume_upload")
        resume_text = ""

        if resume_file is not None:

            if resume_file.size > 5 * 1024 * 1024:
                st.error("Please upload a PDF smaller than 5 MB.")

            else:
                try:
                    resume_text = extract_text(
                        resume_file.getvalue()
                    )
                except Exception:
                    st.error("Could not read this PDF.")

        # ==========================================
        # RECOMMENDED JOB ROLES
        # ==========================================

        with st.container(border=True):

            st.subheader(
                "✨ Recommended Job Roles for Your Resume"
            )

            st.caption(
                "Based on the skills detected from your resume, "
                "here are the best matching job roles."
            )

            if resume_text:

                resume_skills_for_recommendation = detect_skills(
                    resume_text
                )

                if resume_skills_for_recommendation:

                    role_recommendations = recommend_roles(
                        resume_skills_for_recommendation
                    )[:3]

                    recommendation_columns = st.columns(3)

                    for index, role in enumerate(role_recommendations):

                        with recommendation_columns[index]:

                            with st.container(border=True):

                                st.markdown(
                                    f"**{role['Job Role']}**"
                                )

                                st.metric(
                                    "Skill Match",
                                    f"{role['Skill Coverage (%)']}%"
                                )

                                st.progress(
                                    role["Skill Coverage (%)"] / 100
                                )

                                st.caption(
                                    "Matched skills: "
                                    + (
                                        role["Matching Skills"]
                                        or "None detected"
                                    )
                                )

                                if st.button(
                                    "Use This Role",
                                    key=f"use_role_{index}",
                                    use_container_width=True
                                ):

                                    st.session_state["job_role_input"] = (
                                        role["Job Role"]
                                    )

                                    st.rerun()

                else:

                    st.info(
                        "No supported skills detected in this resume."
                    )

            else:

                st.info(
                    "Upload your resume below to see your "
                    "recommended job roles."
                )

        # ==========================================
        # RESUME ANALYZER
        # ==========================================

        with st.container(border=True):

            st.title("Resume Analyzer")

            st.caption(
                "Upload your resume and analyze your skills."
            )

            st.subheader("Upload Your Resume")

            uploaded_file = st.file_uploader(
                "Choose your resume in PDF format",
                type=["pdf"],
                key="resume_upload"
            )

            if uploaded_file is not None and not resume_text:

                try:
                    resume_text = extract_text(
                        uploaded_file.getvalue()
                    )

                    if resume_text:
                        st.success(
                            "Resume text extracted successfully!"
                        )
                    else:
                        st.warning(
                            "No readable text found. "
                            "Please upload a text-based PDF."
                        )

                except Exception:
                    st.error(
                        "Could not read this PDF. "
                        "Please upload a valid PDF."
                    )

            st.subheader("Enter Job Role")

            job_role_input = st.text_input(
                "Job role",
                placeholder=(
                    "e.g. Python Developer, Junior Backend Engineer"
                ),
                label_visibility="collapsed",
                key="job_role_input"
            )

            if st.button(
                "Analyze Skills",
                type="primary",
                use_container_width=True
            ):

                if not resume_text:
                    st.error("Please upload a readable PDF.")

                elif not job_role_input.strip():
                    st.error("Please enter a job role.")

                else:

                    resume_skills = detect_skills(resume_text)
                    job_description = job_role_input.strip()

                    matched_role = find_job_role(job_description)

                    if matched_role:

                        job_skills = JOB_ROLES[matched_role]

                        role_for_similarity = (
                            matched_role + " " + " ".join(job_skills)
                        )

                        skill_source = "Predefined role profile"

                    else:

                        with st.spinner(
                            "Generating job skill profile..."
                        ):

                            ai_profile = generate_skill_profile(
                                job_description
                            )

                        if ai_profile and ai_profile.get("skills"):

                            job_skills = ai_profile["skills"]

                            role_for_similarity = (
                                ai_profile["role"]
                                + " "
                                + " ".join(job_skills)
                            )

                            skill_source = ai_profile["source"]

                        else:
                            st.error(
                                "Could not generate a skill profile. "
                                "Check your Gemini API configuration."
                            )
                            st.stop()

                    resume_skill_map = {
                        skill.lower(): skill
                        for skill in resume_skills
                    }

                    job_skill_map = {
                        skill.lower(): skill
                        for skill in job_skills
                    }

                    matched_skills = sorted(
                        job_skill_map[key]
                        for key in job_skill_map
                        if key in resume_skill_map
                    )

                    missing_skills = sorted(
                        job_skill_map[key]
                        for key in job_skill_map
                        if key not in resume_skill_map
                    )

                    coverage = (
                        round(
                            len(matched_skills)
                            / len(job_skill_map) * 100
                        )
                        if job_skill_map else 0
                    )

                    similarity = calculate_similarity(
                        resume_text,
                        role_for_similarity
                    )

                    recommendations = recommend_roles(resume_skills)

                    report = {
                        "job_description": job_description,
                        "resume_skills": resume_skills,
                        "job_skills": job_skills,
                        "matched_skills": matched_skills,
                        "missing_skills": missing_skills,
                        "coverage": coverage,
                        "similarity": similarity,
                        "recommendations": recommendations,
                        "skill_source": skill_source,
                    }

                    try:

                        save_analysis(
                            coverage=coverage,
                            similarity=similarity,
                            resume_skills=resume_skills,
                            matched_skills=matched_skills,
                            missing_skills=missing_skills,
                            recommendations=recommendations[:3]
                        )

                        st.session_state["latest_analysis"] = report

                        st.session_state["last_job_description"] = (
                            job_description
                        )

                        st.session_state["last_resume_skills"] = (
                            resume_skills
                        )

                        st.success(
                            "Analysis completed and saved successfully!"
                        )

                        st.info(
                            "Open Analysis Results from the left navigation."
                        )

                    except Exception as error:
                        st.error(
                            f"Could not save analysis: {error}"
                        )
    # ==========================================
    # PAGE 2: ANALYSIS RESULTS
    # ==========================================

    elif page == "Analysis Results":

        st.title("Analysis Results")

        report = st.session_state.get("latest_analysis")

        if not report:

            st.info(
                "No analysis available in this session. "
                "Please analyze your resume first."
            )

        else:

            st.caption(
                f"Skill profile source: {report['skill_source']}"
            )

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Resume Skills",
                len(report["resume_skills"])
            )

            col2.metric(
                "Job Skills",
                len(report["job_skills"])
            )

            col3.metric(
                "Matched Skills",
                len(report["matched_skills"])
            )

            st.subheader(
                f"Skill Coverage: {report['coverage']}%"
            )

            st.progress(report["coverage"] / 100)

            st.subheader(
                f"Text Similarity: {report['similarity']}%"
            )

            st.progress(report["similarity"] / 100)

            st.caption(
                "Skill coverage measures detected skill overlap. "
                "Text similarity measures lexical similarity using TF-IDF. "
                "Neither score represents hiring probability."
            )

            st.divider()

            st.subheader("Skills Found in Resume")

            st.write(
                ", ".join(report["resume_skills"])
                or "No supported skills detected."
            )

            st.subheader("Matching Skills")

            if report["matched_skills"]:
                st.success(", ".join(report["matched_skills"]))
            else:
                st.info("No matching skills detected.")

            st.subheader("Skills Not Detected in Resume")

            if report["missing_skills"]:
                st.warning(", ".join(report["missing_skills"]))
            else:
                st.success("All detected job skills were found.")

            st.divider()

            st.header("Recommended Job Roles")

            for role in report["recommendations"][:3]:

                with st.expander(
                    f"{role['Job Role']} — "
                    f"{role['Skill Coverage (%)']}% skill coverage"
                ):

                    st.write(
                        "**Matching skills:**",
                        role["Matching Skills"] or "None detected"
                    )

                    st.write(
                        "**Skills not detected:**",
                        role["Skills Not Detected"] or "None"
                    )

            st.caption(
                "Recommendations are based on detected skills "
                "and the available role profiles."
            )


    # ==========================================
    # PAGE 3: DOWNLOAD ANALYSIS
    # ==========================================

    elif page == "Download Analysis":

        st.title("Download Your Analysis")

        report = st.session_state.get("latest_analysis")

        if not report:

            st.info(
                "Please analyze your resume first to generate reports."
            )

        else:

            st.write(
                f"**Job Role:** {report['job_description']}"
            )

            st.write(
                f"**Skill Coverage:** {report['coverage']}%"
            )

            st.write(
                f"**Text Similarity:** {report['similarity']}%"
            )

            download_report = {
                "resume_skills": report["resume_skills"],
                "job_description_skills": report["job_skills"],
                "matched_skills": report["matched_skills"],
                "missing_skills": report["missing_skills"],
                "skill_coverage_percent": report["coverage"],
                "text_similarity_percent": report["similarity"],
                "recommended_roles": report["recommendations"][:3],
            }

            json_data = json.dumps(
                download_report,
                indent=4
            )

            csv_data = pd.DataFrame([
                {
                    "Job Role": item["Job Role"],
                    "Skill Coverage (%)": item["Skill Coverage (%)"],
                    "Matching Skills": item["Matching Skills"],
                    "Skills Not Detected": item["Skills Not Detected"],
                }
                for item in report["recommendations"]
            ]).to_csv(index=False)

            col1, col2 = st.columns(2)

            with col1:

                st.download_button(
                    "Download JSON Report",
                    data=json_data,
                    file_name="resume_analysis.json",
                    mime="application/json",
                    use_container_width=True
                )

            with col2:

                st.download_button(
                    "Download CSV Report",
                    data=csv_data,
                    file_name="job_role_recommendations.csv",
                    mime="text/csv",
                    use_container_width=True
                )


    # ==========================================
    # PAGE 4: JOB SEARCH
    # ==========================================

    elif page == "Job Search":

        st.title("Search Jobs Across All Platforms")

        st.caption(
            "Explore job opportunities across multiple platforms."
        )

        search_role = st.session_state.get(
            "last_job_description",
            ""
        )

        if not search_role:

            search_role = st.text_input(
                "Enter Job Role",
                placeholder="e.g. Python Developer"
            )

        else:

            st.success(
                f"Selected Job Role: {search_role}"
            )

            if st.button("Change Job Role"):

                st.session_state.pop(
                    "last_job_description",
                    None
                )

                st.rerun()

        if search_role:

            st.divider()

            platform_links = get_platform_search_links(
                job_title=search_role,
                location="India"
            )

            for platform in platform_links:

                st.link_button(
                    f"Search on {platform['platform']}",
                    platform["url"],
                    use_container_width=True
                )

        else:

            st.info(
                "Enter a job role or analyze your resume first."
            )


    # ==========================================
    # PAGE 5: ANALYSIS HISTORY
    # ==========================================

    elif page == "Analysis History":

        st.title("Previous Analysis History")

        st.caption(
            "View and manage your previously saved analyses."
        )

        history = get_analysis_history()

        if history:

            st.write(
                f"Total saved analyses: {len(history)}"
            )

            for item in history:

                with st.container(border=True):

                    st.subheader(
                        f"Analysis #{item['id']}"
                    )

                    st.caption(item["created_at"])

                    col1, col2 = st.columns(2)

                    col1.metric(
                        "Skill Coverage",
                        f"{item['skill_coverage']}%"
                    )

                    col2.metric(
                        "Text Similarity",
                        f"{item['text_similarity']}%"
                    )

                    with st.expander("View Saved Details"):

                        st.write(
                            "**Resume Skills:**",
                            ", ".join(
                                json.loads(item["resume_skills"])
                            )
                        )

                        st.write(
                            "**Matched Skills:**",
                            ", ".join(
                                json.loads(item["matched_skills"])
                            )
                        )

                        st.write(
                            "**Missing Skills:**",
                            ", ".join(
                                json.loads(item["missing_skills"])
                            )
                        )

                        saved_recommendations = json.loads(
                            item["recommendations"]
                        )

                        st.write("**Recommended Roles:**")

                        for role in saved_recommendations:

                            st.write(
                                f"- {role['Job Role']}: "
                                f"{role['Skill Coverage (%)']}% coverage"
                            )

                    if st.button(
                        "Delete This Analysis",
                        key=f"delete_analysis_{item['id']}"
                    ):

                        st.session_state["delete_analysis_id"] = (
                            item["id"]
                        )

                        st.rerun()

            # Confirm individual deletion
            if "delete_analysis_id" in st.session_state:

                delete_id = st.session_state["delete_analysis_id"]

                st.warning(
                    f"Confirm deletion of Analysis #{delete_id}?"
                )

                col1, col2 = st.columns(2)

                with col1:

                    if st.button(
                        "Confirm Delete",
                        type="primary",
                        use_container_width=True
                    ):

                        delete_analysis(delete_id)

                        del st.session_state["delete_analysis_id"]

                        st.rerun()

                with col2:

                    if st.button(
                        "Cancel",
                        use_container_width=True
                    ):

                        del st.session_state["delete_analysis_id"]

                        st.rerun()

            st.divider()

            if st.button("Clear All History"):

                st.session_state["confirm_clear_history"] = True

            if st.session_state.get(
                "confirm_clear_history",
                False
            ):

                st.warning(
                    "This will permanently delete all saved analyses."
                )

                col1, col2 = st.columns(2)

                with col1:

                    if st.button(
                        "Yes, Delete All",
                        type="primary",
                        use_container_width=True
                    ):

                        clear_analysis_history()

                        st.session_state[
                            "confirm_clear_history"
                        ] = False

                        st.session_state.pop(
                            "delete_analysis_id",
                            None
                        )

                        st.rerun()

                with col2:

                    if st.button(
                        "Cancel",
                        use_container_width=True
                    ):

                        st.session_state[
                            "confirm_clear_history"
                        ] = False

                        st.rerun()

        else:

            st.info("No analyses saved yet.")

            st.write(
                "Analyze your resume to start building your history."
            )


