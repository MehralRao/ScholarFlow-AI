
import json
import time
import math

from functools import lru_cache
from groq import Groq, RateLimitError

from config import (
    GROQ_API_KEY,
    GROQ_MODEL,
    REQUEST_TIMEOUT
)


MAX_RETRIES = 1
MAX_RETRY_WAIT = 15


@lru_cache(maxsize=1)
def get_llm_client():

    return Groq(
        api_key=GROQ_API_KEY,
        timeout=REQUEST_TIMEOUT,
        max_retries=0
    )


def get_retry_delay(error):

    response = getattr(error, "response", None)

    if response is None:
        return None

    value = response.headers.get("retry-after")

    if value is None:
        return None

    try:

        delay = float(value)

        if math.isfinite(delay) and delay >= 0:
            return delay

    except (ValueError, TypeError):

        pass

    return None


def generate_json(prompt):

    client = get_llm_client()

    for attempt in range(MAX_RETRIES + 1):

        try:

            response = client.chat.completions.create(
                model=GROQ_MODEL,
                messages=[
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                temperature=0.2,
                reasoning_effort="low",
                reasoning_format="hidden",
                max_completion_tokens=2500,
                response_format={
                    "type": "json_object"
                }
            )

            content = response.choices[0].message.content

            if not content:
                raise ValueError("Empty LLM response.")

            result = json.loads(content)

            if not isinstance(result, dict):
                raise ValueError("Expected a JSON object.")

            if response.usage:

                print(
                    "[LLM USAGE]",
                    "Input tokens:",
                    response.usage.prompt_tokens,
                    "| Output tokens:",
                    response.usage.completion_tokens,
                    "| Total:",
                    response.usage.total_tokens
                )

            return result

        except RateLimitError as error:

            delay = get_retry_delay(error)

            print("\n[RATE LIMIT DETECTED]")

            if delay is not None:

                print(
                    "Provider retry delay:",
                    round(delay, 2),
                    "seconds"
                )

            if (
                attempt < MAX_RETRIES
                and delay is not None
                and delay + 1 <= MAX_RETRY_WAIT
            ):

                wait_time = delay + 1

                print(
                    "Retrying after",
                    round(wait_time, 2),
                    "seconds..."
                )

                time.sleep(wait_time)

            else:

                print(
                    "Stopping API requests to "
                    "avoid exceeding the quota."
                )

                raise
