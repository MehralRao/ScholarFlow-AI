import requests
from groq import Groq

from config import (
    GROQ_API_KEY,
    GROQ_MODEL,
    OPENALEX_API_KEY,
    REQUEST_TIMEOUT
)


def safe_message(message):
    message = str(message)

    for key in [GROQ_API_KEY, OPENALEX_API_KEY]:
        if key:
            message = message.replace(key, "[REDACTED]")

    return message


def test_groq():
    print("\nTesting Groq API...")

    try:
        client = Groq(
            api_key=GROQ_API_KEY.strip(),
            timeout=REQUEST_TIMEOUT,
            max_retries=0
        )

        print("Checking available models...")

        models = client.models.list()
        model_ids = [model.id for model in models.data]

        print("API authentication successful.")
        print("Selected model:", GROQ_MODEL)

        if GROQ_MODEL not in model_ids:
            print("Selected model is unavailable.")
            print("Available models:", model_ids)
            return

        response = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[
                {
                    "role": "user",
                    "content": "Say hello."
                }
            ],
            reasoning_effort="low",
            max_completion_tokens=512
        )

        print("Groq connection successful!")
        print("Response:", response.choices[0].message.content)

    except Exception as e:
        print("Error type:", type(e).__name__)
        print("Error details:", safe_message(e))


def test_openalex():
    print("\nTesting OpenAlex API...")

    try:
        url = "https://api.openalex.org/works"

        params = {
            "search": "artificial intelligence",
            "per_page": 3
        }

        headers = {}

        if OPENALEX_API_KEY:
            headers["Authorization"] = (
                "Bearer " + OPENALEX_API_KEY.strip()
            )

        response = requests.get(
            url,
            params=params,
            headers=headers,
            timeout=REQUEST_TIMEOUT
        )

        print("HTTP status:", response.status_code)

        if response.status_code != 200:
            print("Error details:", safe_message(response.text))
            return

        print("OpenAlex connection successful!")

        for i, paper in enumerate(response.json()["results"], 1):
            print(f"{i}. {paper['display_name']}")
            print("   Year:", paper["publication_year"])

    except Exception as e:
        print("Error details:", safe_message(e))


if __name__ == "__main__":
    print("=" * 50)
    print("SCHOLARFLOW AI - CONNECTION TEST")
    print("=" * 50)

    test_groq()
    test_openalex()