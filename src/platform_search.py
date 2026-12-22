
from urllib.parse import quote_plus


def get_platform_search_links(job_title, location="India"):
    """
    Generate India-wide job-search links with a 15-day freshness filter.
    """

    if not job_title or not job_title.strip():
        return []

    keyword = quote_plus(job_title.strip())

    platforms = [
        {
            "platform": "LinkedIn",
            "url": (
                "https://www.linkedin.com/jobs/search/"
                f"?keywords={keyword}"
                "&location=India"
                "&geoId=102713980"
                "&f_TPR=r1296000"
            ),
        },
        {
            "platform": "Indeed",
            "url": (
                "https://in.indeed.com/jobs"
                f"?q={keyword}"
                "&l=India"
                "&fromage=15"
            ),
        },
        {
            "platform": "Naukri",
            "url": (
                "https://www.naukri.com/jobs-in-india"
                f"?k={keyword}"
                "&jobAge=15"
            ),
        },
        {
            "platform": "Adzuna",
            "url": (
                "https://www.adzuna.in/search"
                f"?q={keyword}"
                "&where=India"
                "&sort_by=date"
            ),
        },
        {
            "platform": "National Career Service",
            "url": "https://www.ncs.gov.in/",
        },
    ]

    return platforms

