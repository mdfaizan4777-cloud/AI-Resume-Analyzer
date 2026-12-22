import json
import re
from io import BytesIO

import pandas as pd
import pymupdf
import streamlit as st
import textwrap

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.ai_matcher import (
    extract_resume_skills,
    generate_role_recommendations,
    generate_skill_profile,
)

from src.database import (
    clear_analysis_history,
    delete_analysis,
    get_analysis_history,
    initialize_database,
    save_analysis,
)

from src.platform_search import get_platform_search_links


def render_html(html, **kwargs):
    st.html(textwrap.dedent(html).strip())


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="AI Resume Assistant",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

MAX_FILE_SIZE = 10 * 1024 * 1024

initialize_database()


# =========================================================
# CUSTOM CSS - PURPLE NEON DASHBOARD
# =========================================================
render_html(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    :root {
        --bg: #080518;
        --sidebar: #0b071c;
        --panel: #100b22;
        --purple: #a000ff;
        --pink: #e34cff;
        --text: #f7f2ff;
        --muted: #c9bfdc;
    }

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    .stApp {
        background:
            radial-gradient(circle at 45% 20%,
            rgba(80, 0, 150, .13), transparent 34%),
            var(--bg);
        color: var(--text);
        overflow-x: hidden;
    }

    [data-testid="stHeader"] {
        background: transparent;
    }

    /* SIDEBAR */
    [data-testid="stSidebar"] {
        background: var(--sidebar);
        border-right: 1px solid #30204f;
        min-width: 250px;
    }

    [data-testid="stSidebar"] > div:first-child {
        padding-top: .8rem;
    }

    .brand {
        display: flex;
        align-items: center;
        gap: 12px;
        margin: 2px 0 24px;
    }

    .brand-icon {
        display: flex;
        align-items: center;
        justify-content: center;
        min-width: 48px;
        height: 48px;
        border: 2px solid #d72cff;
        border-radius: 50%;
        color: #f16bff;
        font-size: 25px;
        box-shadow: 0 0 17px rgba(195, 30, 255, .65);
    }

    .brand-title {
        color: white;
        font-size: 17px;
        font-weight: 800;
    }

    .brand-subtitle {
        color: #d4c9e7;
        font-size: 11px;
        margin-top: 4px;
    }

    .sidebar-rule {
        border-top: 1px solid #493266;
        margin: 14px 0 8px;
    }

    /* MAIN CONTENT */
    .block-container {
        max-width: 100% !important;
        padding-top: .8rem !important;
        padding-bottom: .5rem !important;
        padding-left: 1rem !important;
        padding-right: 1rem !important;
    }

    .intro {
        font-size: 17px;
        font-weight: 500;
        color: #f7f2ff;
        margin: 10px 0 14px;
    }

    /* UPLOAD BOX */
    .upload-shell {
        padding: 12px;
        border: 1px solid #a52aff;
        border-radius: 20px;
        background: linear-gradient(140deg, #1a0b40, #100a2c);
        box-shadow: 0 0 14px rgba(133, 20, 220, .25);
        margin-bottom: 6px;
    }

    .upload-inner {
        border: 2px dashed #e34cff;
        border-radius: 16px;
        text-align: center;
        padding: 12px 10px;
    }

    .pdf-icon {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        width: 52px;
        height: 52px;
        border-radius: 50%;
        background: radial-gradient(circle, #e000ff, #6900c8);
        box-shadow: 0 0 22px rgba(202, 0, 255, .6);
        font-size: 25px;
    }

    .upload-title {
        font-size: 21px;
        font-weight: 800;
        color: white;
        margin: 5px 0;
    }

    .upload-subtitle {
        color: #e8def5;
        font-size: 12px;
    }

    .upload-meta {
        text-align: center;
        color: #eee6fa;
        font-size: 12px;
        margin: 6px 0;
    }


    /* SECTION LABELS */
    .section-label {
        color: white;
        font-size: 15px;
        font-weight: 700;
        margin: 10px 0 5px;
    }

    /* REAL FILE UPLOADER */
    div[data-testid="stFileUploader"] {
        margin-top: 3px;
        width: 100%;
    }

    div[data-testid="stFileUploaderDropzone"] {
        background: transparent !important;
        border: none !important;
        box-shadow: none !important;
        padding: 7px !important;
        display: flex !important;
        justify-content: center !important;
        align-items: center !important;
    }

    div[data-testid="stFileUploaderDropzone"]:hover {
        border-color: #df4cff;
    }

    div[data-testid="stFileUploaderDropzone"] p,
    div[data-testid="stFileUploaderDropzone"] small {
        display: none !important;
    }


    div[data-testid="stFileUploaderDropzone"] button {
        background: linear-gradient(90deg, #8500ed, #bd00ff);
        color: white;
        border: 0;
        border-radius: 10px;
        font-weight: 700;
        display: block;
        margin: 0 auto !important;
    }

    /* JOB ROLE INPUT */
    div[data-testid="stTextInput"] input {
        background: #211737;
        border: 1px solid #9875c7;
        border-radius: 12px;
        color: white;
        min-height: 42px;
    }

    div[data-testid="stTextInput"] input:focus {
        border-color: #e34cff;
        box-shadow: 0 0 0 1px #e34cff;
    }

    /* BUTTONS */
    div.stButton > button {
        border-radius: 12px;
        border: 1px solid #76519b;
        background: #17102d;
        color: white;
        min-height: 40px;
        font-weight: 600;
    }

    div.stButton > button[kind="primary"] {
        background: linear-gradient(90deg, #8500ed, #bd00ff);
        color: white;
        border: 1px solid #e34cff;
        border-radius: 28px;
        min-height: 45px;
        font-size: 15px;
        font-weight: 800;
        box-shadow: 0 0 16px rgba(160, 0, 255, .42);
    }

    div.stButton > button:hover {
        border-color: #ef83ff;
        color: white;
        box-shadow: 0 0 12px rgba(180, 40, 255, .25);
    }

    /* RIGHT SIDE PANELS */
    .panel {
        background: linear-gradient(145deg, #130d28, #0d091b);
        border: 1px solid #51406e;
        border-radius: 16px;
        padding: 11px;
        margin-bottom: 10px;
        min-width: 0;
    }

    .panel-heading {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 8px;
        font-size: 18px;
        font-weight: 800;
        color: white;
        margin-bottom: 6px;
    }

    .panel-heading span {
        color: #e45aff;
        font-size: 12px;
        font-weight: 700;
    }

    .history-row, .role-row {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 12px;
        width: 100%;
        box-sizing: border-box;
        padding: 14px 16px;
        margin-bottom: 10px;
        border-radius: 12px;
        background: #17102d;
        border: 1px solid #35264d;
    }

    .history-name {
        font-weight: 600;
    }

    .history-date {
        color: #c9bfdc;
        font-size: 10px;
        margin-top: 3px;
    }

    .pdf-chip {
        display: inline-block;
        background: #e52c45;
        border-radius: 5px;
        padding: 5px 7px;
        margin-right: 7px;
        font-size: 10px;
        font-weight: 800;
    }

    .status-chip {
        display: inline-block;
        background: #087c2d;
        border-radius: 20px;
        padding: 5px 8px;
        color: white;
        font-size: 10px;
        font-weight: 700;
        white-space: nowrap;
    }

    .match-chip {
        flex-shrink: 0;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        white-space: nowrap;
        padding: 7px 12px;
        border-radius: 20px;
        background: #253b32;
        color: #7df0b0;
        font-size: 12px;
        font-weight: 600;
    }

    .role-name {
         flex: 1;
         min-width: 0;
         color: #ffffff;
         font-size: 15px;
         font-weight: 600;
         white-space: normal;
         overflow-wrap: break-word;
         word-break: normal;
    }

    /* FEATURE CARDS */
    .feature-card {
        background: #17102d;
        border: 1px solid #554073;
        border-radius: 14px;
        min-height: 70px;
        padding: 7px 3px;
        text-align: center;
    }

    .feature-icon {
        font-size: 24px;
        color: #ed50f9;
    }

    .feature-title {
        font-size: 11px;
        color: white;
        font-weight: 600;
        margin-top: 3px;
    }

    /* GENERAL ELEMENTS */
    .stAlert {
        border-radius: 12px;
    }

    h1, h2, h3, h4, p, label {
        color: var(--text);
    }

    [data-testid="stMetric"] {
        background: #17102d;
        border: 1px solid #493365;
        padding: 10px;
        border-radius: 12px;
    }

    a {
        color: #ef72ff !important;
    }

    /* DESKTOP COMPACT LAYOUT */
    @media (min-width: 1100px) {
        .intro {
            font-size: 16px;
        }

        .upload-shell {
            padding: 10px;
        }

        .upload-inner {
            padding: 10px;
        }

        .panel {
            padding: 9px;
        }
    }

    /* TABLET AND MOBILE */
    @media (max-width: 900px) {
        .block-container {
            padding-left: .7rem !important;
            padding-right: .7rem !important;
        }

        .intro {
            font-size: 15px;
        }

        .panel-heading {
            font-size: 16px;
        }

        .brand-title {
            font-size: 15px;
        }
    }

    </style>
    """,
    #unsafe_allow_html=True,
)


# =========================================================
# HELPER FUNCTIONS
# =========================================================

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


def calculate_similarity(resume_text, job_description):
    """Calculate TF-IDF cosine similarity between resume and role profile."""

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


def find_job_role(user_input):
    """Normalize a user-entered job title without a predefined role list."""

    if not user_input or not user_input.strip():
        return None

    return " ".join(user_input.strip().split())


def safe_json_list(value):
    """Safely read JSON lists from SQLite records."""

    if isinstance(value, list):
        return value

    try:
        parsed = json.loads(value or "[]")
        return parsed if isinstance(parsed, list) else []
    except (TypeError, json.JSONDecodeError):
        return []


def get_current_recommendations(resume_text):
    """Return Gemini role recommendations for the current resume."""

    if not resume_text or not resume_text.strip():
        return []

    # Avoid calling Gemini again on every Streamlit rerun for the same resume.
    resume_key = str(hash(resume_text))
    cached_key = st.session_state.get("recommendations_resume_key")
    saved = st.session_state.get("role_recommendations", [])

    if saved and cached_key == resume_key:
        return saved[:5]

    with st.spinner("Gemini is analyzing your resume and recommending roles..."):
        resume_skills = extract_resume_skills(resume_text)

        if not resume_skills:
            st.session_state["role_recommendations"] = []
            st.session_state["recommendations_resume_key"] = resume_key
            return []

        recommendations = generate_role_recommendations(
            resume_text,
            resume_skills
        )

    recommendations = recommendations or []
    st.session_state["role_recommendations"] = recommendations[:5]
    st.session_state["recommendations_resume_key"] = resume_key
    return recommendations[:5]


# =========================================================
# COMPLETE RESUME ANALYSIS FUNCTION
# =========================================================

def run_resume_analysis(resume_text, job_description):

    resume_skills = extract_resume_skills(resume_text)

    if not resume_skills:
        st.error(
            "Gemini could not extract skills from this resume. "
            "Check your Gemini API key, model availability, and resume text."
        )
        return False

    job_title = find_job_role(job_description)

    with st.spinner("Gemini is generating the required job skills..."):
        ai_profile = generate_skill_profile(job_title)

    if not ai_profile or not ai_profile.get("skills"):
        st.error(
            "Gemini could not generate the job skill profile. "
            "Please check your API configuration and try again."
        )
        return False

    job_skills = ai_profile["skills"]
    role_for_similarity = (
        ai_profile.get("role", job_title)
        + " "
        + " ".join(job_skills)
    )
    skill_source = "Gemini AI"

    resume_skill_map = {
        skill.strip().casefold(): skill.strip()
        for skill in resume_skills
        if isinstance(skill, str) and skill.strip()
    }
    job_skill_map = {
        skill.strip().casefold(): skill.strip()
        for skill in job_skills
        if isinstance(skill, str) and skill.strip()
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
        round(len(matched_skills) / len(job_skill_map) * 100)
        if job_skill_map else 0
    )

    similarity = calculate_similarity(
        resume_text,
        role_for_similarity
    )

    with st.spinner("Gemini is finding suitable job roles..."):
        recommendations = generate_role_recommendations(
            resume_text,
            resume_skills
        )

    recommendations = recommendations or []
    recommendation_source = "Gemini AI" if recommendations else "Unavailable"

    st.session_state["role_recommendations"] = recommendations[:5]
    st.session_state["recommendations_resume_key"] = str(hash(resume_text))

    report = {
        "job_description": job_description,
        "resume_skills": resume_skills,
        "job_skills": job_skills,
        "matched_skills": matched_skills,
        "missing_skills": missing_skills,
        "coverage": coverage,
        "similarity": similarity,
        "recommendations": recommendations[:5],
        "skill_source": skill_source,
        "recommendation_source": recommendation_source,
    }

    save_analysis(
        coverage=coverage,
        similarity=similarity,
        resume_skills=resume_skills,
        matched_skills=matched_skills,
        missing_skills=missing_skills,
        recommendations=recommendations[:5]
    )

    st.session_state["latest_analysis"] = report
    st.session_state["last_job_description"] = job_description
    st.session_state["last_resume_skills"] = resume_skills
    st.session_state["selected_page"] = "Analysis Results"

    return True


# =========================================================
# SESSION STATE
# =========================================================

if "selected_page" not in st.session_state:
    st.session_state["selected_page"] = "Resume Analyzer"

if "latest_analysis" not in st.session_state:
    st.session_state["latest_analysis"] = None

if "job_role_input" not in st.session_state:
    st.session_state["job_role_input"] = ""

if "role_recommendations" not in st.session_state:
    st.session_state["role_recommendations"] = []


# =========================================================
# SIDEBAR NAVIGATION
# =========================================================

PAGES = [
    ("💬", "Resume Analyzer"),
    ("📝", "Analysis Results"),
    ("📥", "Download Analysis"),
    ("🔍", "Job Search"),
    ("◷", "Analysis History"),
]

with st.sidebar:

    st.markdown(
        """
        <div class="brand">
            <div class="brand-icon">🧠</div>
            <div>
                <div class="brand-title">
                    AI Resume Assistant
                </div>
                <div class="brand-subtitle">
                    Resume Analyzer &amp; Job Matcher
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    for icon, page_name in PAGES:

        is_active = (
            st.session_state["selected_page"] == page_name
        )

        if st.button(
            f"{icon}   {page_name}",
            key=f"nav_{page_name}",
            type="primary" if is_active else "secondary",
            use_container_width=True
        ):

            st.session_state["selected_page"] = page_name
            st.rerun()

    st.markdown(
        '<div class="sidebar-rule"></div>',
        unsafe_allow_html=True
    )

    st.caption("AI-powered career assistance")


page = st.session_state["selected_page"]


# =========================================================
# PAGE 1: RESUME ANALYZER DASHBOARD
# =========================================================

if page == "Resume Analyzer":

    left_col, right_col = st.columns(
        [1.65, 1.05],
        gap="large"
    )

    # -----------------------------------------------------
    # LEFT SECTION
    # -----------------------------------------------------

    with left_col:

        render_html(
            """
            <div class="intro">
                Analyze your resume, find the best job matches,
                and grow your career.
            </div>
            """,
            unsafe_allow_html=True
        )

        # Upload design.

        render_html(
            """
            <div class="upload-shell">
                <div class="upload-inner">
                    <div class="pdf-icon">📄</div>

                    <div class="upload-title">
                        Upload Your Resume
                    </div>

                    <div class="upload-subtitle">
                        Drag &amp; drop your resume (PDF) here,
                        or click to browse
                    </div>
                </div>
            </div>

            <div class="upload-meta">
                Supported format: PDF
                &nbsp; | &nbsp;
                Max size: 10 MB
            </div>
            """,
            unsafe_allow_html=True
        )

        uploaded_file = st.file_uploader(
            "Choose PDF",
            type=["pdf"],
            key="resume_upload",
            help="Upload a PDF resume up to 10 MB."
        )

        resume_text = ""

        if uploaded_file is not None:

            if uploaded_file.size > MAX_FILE_SIZE:

                st.error(
                    "The selected PDF is larger than 10 MB."
                )

            else:

                try:

                    resume_text = extract_text(
                        uploaded_file.getvalue()
                    )

                    if resume_text:

                        st.success(
                            f"Ready to analyze: {uploaded_file.name}"
                        )

                    else:

                        st.warning(
                            "No selectable text was found. "
                            "Please upload a text-based PDF."
                        )

                except Exception as error:

                    st.error(
                        f"Could not read this PDF: {error}"
                    )

        # Job role input.

        render_html(
            """
            <div class="section-label">
                💼 &nbsp; Enter Job Role (optional)
            </div>
            """,
            #unsafe_allow_html=True
        )

        job_role_input = st.text_input(
            "Job role",
            placeholder=(
                "e.g., Flutter Developer, Python Backend Engineer, AI Engineer..."
            ),
            label_visibility="collapsed",
            key="job_role_input"
        )

        # Analyze button.

        if st.button(
            "✨  Analyze Resume  →",
            type="primary",
            use_container_width=True,
            key="analyze_resume_button"
        ):

            if uploaded_file is None:

                st.error("Please upload your resume first.")

            elif uploaded_file.size > MAX_FILE_SIZE:

                st.error(
                    "Please upload a PDF smaller than 10 MB."
                )

            elif not resume_text:

                st.error("No readable text found in this PDF.")

            else:

                role_to_analyze = job_role_input.strip()

                # If no role is entered, ask Gemini to recommend roles
                # and use its top recommendation for the comparison.

                try:
                    if not role_to_analyze:
                        resume_skills = extract_resume_skills(resume_text)

                        if not resume_skills:
                            st.error(
                                "Gemini could not extract skills from your resume. "
                                "Please check your API key and try again."
                            )
                            st.stop()

                        with st.spinner(
                            "Gemini is finding the best job role for your resume..."
                        ):
                            auto_recommendations = generate_role_recommendations(
                                resume_text,
                                resume_skills
                            )

                        if not auto_recommendations:
                            st.error(
                                "Gemini could not recommend a suitable role. "
                                "Please enter a job role manually and try again."
                            )
                            st.stop()

                        role_to_analyze = auto_recommendations[0]["Job Role"]
                        st.info(
                            "Gemini selected your closest role match: "
                            + role_to_analyze
                        )

                    completed = run_resume_analysis(
                        resume_text,
                        role_to_analyze
                    )

                    if completed:
                        st.success(
                            "Resume analysis completed and saved."
                        )
                        st.rerun()

                except Exception as error:
                    st.error(f"Analysis failed: {error}")

        # Bottom feature cards.

        st.write("")

        feature_cols = st.columns(4)

        feature_data = [
            ("📊", "Extract Skills"),
            ("🎯", "Match Jobs"),
            ("📚", "Find Gaps"),
            ("💡", "Get Suggestions"),
        ]

        for col, (icon, title) in zip(
            feature_cols,
            feature_data
        ):

            with col:

                render_html(
                    f"""
                    <div class="feature-card">
                        <div class="feature-icon">
                            {icon}
                        </div>

                        <div class="feature-title">
                            {title}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

    # -----------------------------------------------------
    # RIGHT SECTION
    # -----------------------------------------------------

    with right_col:

        # Recent analysis panel.

        history = [
            dict(row)
            for row in (get_analysis_history() or [])
        ]

        render_html(
            """

              <div class="panel">
                 <div class="panel-heading">
                  
                  📋 Recent Analyses
             </div>
    """
)
        if history:

            for item in history[:3]:

                created = item.get(
                    "created_at",
                    "Date unavailable"
                )

                render_html(
                    f"""
                    <div class="history-row">
                        <div>
                            <span class="pdf-chip">PDF</span>

                            <span class="history-name">
                                Analysis #{item.get('id', '')}
                            </span>

                            <div class="history-date">
                                {created}
                            </div>
                        </div>

                        <span class="status-chip">
                            ✓ Saved
                        </span>
                    </div>
                    """,
                    #unsafe_allow_html=True
                )

        else:

            st.markdown(
                """
                <div class="history-row">
                    Your completed analyses will appear here.
                </div>
                """,
                #unsafe_allow_html=True
            )

        st.markdown("</div>", unsafe_allow_html=True)

        # Recommended job roles.

        recommendations = get_current_recommendations(
            resume_text
        )

        render_html(
            """
            <div class="panel">
                <div class="panel-heading">
                    💼 Recommended Job Roles
                </div>
            """,
           # unsafe_allow_html=True
        )

        if recommendations:

            for role in recommendations[:5]:

                role_name = role.get("Job Role", "Job role")
                score = int(role.get("Skill Coverage (%)", 0))

                st.markdown(
                    f"""
                    <div class="role-row">
                         <div class="role-name">{role_name}</div>
                        <div class="match-chip">{score}% Match</div>
                    </div>
                     """,
                     unsafe_allow_html=True
                )

        else:

             st.markdown(
                """
                <div class="role-row">
                    Upload a resume to see recommended roles.
                </div>
                """,
                 unsafe_allow_html=True
            )

        render_html("</div>", unsafe_allow_html=True)


# =========================================================
# PAGE 2: ANALYSIS RESULTS
# =========================================================

elif page == "Analysis Results":

    st.title("Analysis Results")

    report = st.session_state.get("latest_analysis")

    if not report:

        st.info(
            "No analysis is available in this session. "
            "Analyze your resume first, or view saved records "
            "in Analysis History."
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

        st.progress(
            report["coverage"] / 100
        )

        st.subheader(
            f"Text Similarity: {report['similarity']}%"
        )

        st.progress(
            report["similarity"] / 100
        )

        st.caption(
            "Skill coverage measures detected skill overlap. "
            "Text similarity uses TF-IDF cosine similarity. "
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

            st.success(
                ", ".join(report["matched_skills"])
            )

        else:

            st.info("No matching skills detected.")

        st.subheader("Skills Not Detected in Resume")

        if report["missing_skills"]:

            st.warning(
                ", ".join(report["missing_skills"])
            )

        else:

            st.success(
                "All detected job skills were found."
            )

        st.divider()

        st.header("Recommended Job Roles")

        for role in report["recommendations"][:5]:

            with st.expander(
                f"{role['Job Role']} — "
                f"{role['Skill Coverage (%)']}% skill coverage"
            ):

                st.write(
                    "**Matching skills:**",
                    role.get("Matching Skills") or "None detected"
                )

                st.write(
                    "**Skills not detected:**",
                    role.get("Skills Not Detected") or "None detected"
                )


# =========================================================
# PAGE 3: DOWNLOAD ANALYSIS
# =========================================================

elif page == "Download Analysis":

    st.title("Download Your Analysis")

    report = st.session_state.get("latest_analysis")

    if not report:

        st.info(
            "Please analyze your resume first to generate a report."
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
            "job_description": report["job_description"],
            "job_description_skills": report["job_skills"],
            "matched_skills": report["matched_skills"],
            "missing_skills": report["missing_skills"],
            "skill_coverage_percent": report["coverage"],
            "text_similarity_percent": report["similarity"],
            "recommended_roles": report["recommendations"][:5],
        }

        json_data = json.dumps(
            download_report,
            indent=4
        )

        csv_data = pd.DataFrame([
            {
                "Job Role": item["Job Role"],
                "Skill Coverage (%)": item["Skill Coverage (%)"],
                "Matching Skills": item.get(
                    "Matching Skills", ""
                ),
                "Skills Not Detected": item.get(
                    "Skills Not Detected", ""
                ),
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


# =========================================================
# PAGE 4: JOB SEARCH
# =========================================================

elif page == "Job Search":

    st.title("Search Jobs Across All Platforms")

    st.caption(
        "Explore job opportunities across multiple platforms."
    )

    previous_role = st.session_state.get(
        "last_job_description",
        ""
    )

    search_role = st.text_input(
        "Enter Job Role",
        value=previous_role,
        placeholder="e.g. Python Developer",
        key="job_search_role"
    )

    if search_role.strip():

        st.divider()

        try:

            platform_links = get_platform_search_links(
                job_title=search_role.strip(),
                location="India"
            )

            if platform_links:

                for platform in platform_links:

                    st.link_button(
                        f"Search on {platform['platform']}",
                        platform["url"],
                        use_container_width=True
                    )

            else:

                st.info(
                    "No job search links were returned."
                )

        except Exception as error:

            st.error(
                f"Could not create job search links: {error}"
            )

    else:

        st.info(
            "Enter a job role to search across job platforms."
        )


# =========================================================
# PAGE 5: ANALYSIS HISTORY
# =========================================================

elif page == "Analysis History":

    st.title("Analysis History")

    st.caption(
        "View and manage analyses saved in your SQLite database."
    )

    history = [
        dict(row)
        for row in (get_analysis_history() or [])
    ]

    if history:

        st.write(
            f"Total saved analyses: {len(history)}"
        )

        for item in history:

            analysis_id = item.get("id")

            with st.container(border=True):

                st.subheader(
                    f"Analysis #{analysis_id}"
                )

                st.caption(
                    item.get(
                        "created_at",
                        "Date unavailable"
                    )
                )

                col1, col2 = st.columns(2)

                col1.metric(
                    "Skill Coverage",
                    f"{item.get('skill_coverage', 0)}%"
                )

                col2.metric(
                    "Text Similarity",
                    f"{item.get('text_similarity', 0)}%"
                )

                with st.expander("View Saved Details"):

                    st.write(
                        "**Resume Skills:**",
                        ", ".join(
                            safe_json_list(
                                item.get("resume_skills")
                            )
                        )
                    )

                    st.write(
                        "**Matched Skills:**",
                        ", ".join(
                            safe_json_list(
                                item.get("matched_skills")
                            )
                        )
                    )

                    st.write(
                        "**Missing Skills:**",
                        ", ".join(
                            safe_json_list(
                                item.get("missing_skills")
                            )
                        )
                    )

                    saved_recommendations = safe_json_list(
                        item.get("recommendations")
                    )

                    st.write("**Recommended Roles:**")

                    for role in saved_recommendations:

                        st.write(
                            f"- {role.get('Job Role', 'Role')}: "
                            f"{role.get('Skill Coverage (%)', 0)}% coverage"
                        )

                if st.button(
                    "Delete This Analysis",
                    key=f"delete_analysis_{analysis_id}"
                ):

                    st.session_state["delete_analysis_id"] = (
                        analysis_id
                    )

                    st.rerun()

        # Confirm individual deletion.

        if "delete_analysis_id" in st.session_state:

            delete_id = st.session_state["delete_analysis_id"]

            st.warning(
                f"Confirm deletion of Analysis #{delete_id}?"
            )

            confirm_col, cancel_col = st.columns(2)

            with confirm_col:

                if st.button(
                    "Confirm Delete",
                    type="primary",
                    use_container_width=True
                ):

                    delete_analysis(delete_id)

                    st.session_state.pop(
                        "delete_analysis_id",
                        None
                    )

                    st.rerun()

            with cancel_col:

                if st.button(
                    "Cancel",
                    use_container_width=True
                ):

                    st.session_state.pop(
                        "delete_analysis_id",
                        None
                    )

                    st.rerun()

        st.divider()

        # Clear complete history.

        if st.button("Clear All History"):

            st.session_state["confirm_clear_history"] = True

        if st.session_state.get(
            "confirm_clear_history",
            False
        ):

            st.warning(
                "This will permanently delete all saved analyses."
            )

            confirm_col, cancel_col = st.columns(2)

            with confirm_col:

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

            with cancel_col:

                if st.button(
                    "Cancel Clear",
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