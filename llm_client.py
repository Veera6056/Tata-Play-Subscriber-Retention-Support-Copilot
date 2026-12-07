import os
import time
import requests
import mock_llm

BASE_DELAY = 0.05
RECOVERED_RATE_LIMITS = 0
def build_headers(api_key):
    """
        Create Authorization and Content-Type headers.
    """

    return {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}


def build_payload(messages, temperature=0.0, max_tokens=300):
    """
        Build chat completion request payload.
        """
    return {
        "model": "openai/gpt-4o-mini",
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens
    }


def call_llm(messages, temperature=0.0, max_tokens=300):
    """
        Call mock or live LLM endpoint, handling retries
        for HTTP 429 responses.
        """

    llm_mode = os.getenv("LLM_MODE", "mock").lower()

    if llm_mode == "live":

        url = os.getenv("LLM_URL")
        api_key = os.getenv("LLM_API_KEY")

        if not api_key:
            raise RuntimeError(
                "LLM_API_KEY missing."
            )

        post_fn = requests.post

    else:

        url = mock_llm.URL
        api_key = "mock-key"
        post_fn = mock_llm.post

    headers = build_headers(api_key)
    payload = build_payload(messages, temperature, max_tokens)
    retries = 3

    for n in range(retries + 1):

        response = post_fn(url, headers=headers, json=payload)
        status = response.status_code

        if status == 200:

            data = response.json()

            finish_reason = (data["choices"][0].get("finish_reason"))

            if finish_reason == "length":

                print("Warning: response " "truncated because " "finish_reason='length'")

            return data["choices"][0]["message"]["content"]

        # Retry only 429
        if status == 429:
            global RECOVERED_RATE_LIMITS

            if n < retries:
                RECOVERED_RATE_LIMITS += 1
                delay = (BASE_DELAY * (2 ** n))
                time.sleep(delay)
                continue

            raise RuntimeError("Maximum retries exceeded " "after rate limiting.")

        # No retry errors
        if status == 400:

            raise RuntimeError("Bad request (400).")

        if status == 401:

            raise RuntimeError("Unauthorized (401).")

        if status == 404:

            raise RuntimeError("Endpoint not found (404).")

        raise RuntimeError(f"Unexpected HTTP status: " f"{status}" )

    raise RuntimeError("LLM call failed.")


if __name__ == "__main__":

    mock_llm.reset()

    messages = [
        {
            "role": "user",
            "content": "Hello"
        }
    ]

    response = call_llm(messages)
    print(response)