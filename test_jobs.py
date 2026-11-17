
from src.job_finder import find_recent_jobs

jobs = find_recent_jobs(
    job_title="Python Developer",
    resume_skills=[
        "Python",
        "SQL",
        "Git",
        "REST APIs",
        "OOP",
        "Java"
    ],
    days=7
)

print("\nRecent jobs found:", len(jobs))

for job in jobs[:10]:
    print("\n" + "=" * 45)
    print("Title:", job["title"])
    print("Company:", job["company"])
    print("Location:", job["location"])
    print("Posted:", job["posted"])
    print("Match:", str(job["match_score"]) + "%")
    print("Apply/listing URL:", job["apply_url"])
