
from urllib.parse import quote_plus


def get_platform_search_links(job_title, location="India"):
    """
    Generate job-search links for multiple platforms.
    """

    if not job_title or not job_title.strip():
        return []

    keyword = quote_plus(job_title.strip())
    place = quote_plus(location.strip())

    platforms = [
        {
            "platform": "LinkedIn",
            "url": (
                "https://www.linkedin.com/jobs/search/"
                f"?keywords={keyword}&location={place}"
            ),
        },
        {
            "platform": "Indeed",
            "url": (
                "https://in.indeed.com/jobs"
                f"?q={keyword}&l={place}"
            ),
        },
        {
            "platform": "Naukri",
            "url": (
                "https://www.naukri.com/jobs-in-india"
                f"?k={keyword}"
            ),
        },
        {
            
             "platform": "Adzuna",
             "url": (
                "https://www.adzuna.in/search"
                f"?q={keyword}"
             ),
        },        
         
        {
            "platform": "National Career Service",
            "url": "https://www.ncs.gov.in/",
        },
    ]

    return platforms
