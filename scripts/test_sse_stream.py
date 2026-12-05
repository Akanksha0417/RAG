
import getpass
import json

import requests

BASE_URL = "http://localhost:8000"


def main():
    email = input("Enter your registered email:")
    password = getpass.getpass("Enter your password: ")

    # Step 1: Authenticate and obtain JWT.
    login_response = requests.post(
        f"{BASE_URL}/login",
        data={
            "username": email,
            "password": password,
        },
        timeout=30,
    )

    if login_response.status_code != 200:
        print("Login failed:", login_response.text)
        return

    token = login_response.json()["access_token"]

    print("\nLogin successful. Starting SSE stream...\n")

    # Step 2: Open authenticated streaming connection.
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "text/event-stream",
    }

    payload = {
        "prompt": "Explain how Server-Sent Events work in FastAPI.",
        "temperature": 0.3,
    }

    with requests.post(
        f"{BASE_URL}/genai/chat/stream",
        headers=headers,
        json=payload,
        stream=True,
        timeout=(10, 300),
    ) as response:

        if response.status_code != 200:
            print("Streaming failed:", response.status_code)
            print(response.text)
            return

        print("Assistant response:\n")

        for line in response.iter_lines(decode_unicode=True):
            if not line:
                continue

            if line.startswith("data: "):
                data = line[6:]

                if data == "[DONE]":
                    print("\n\nStream completed.")
                    break

                try:
                    event = json.loads(data)
                except json.JSONDecodeError:
                    print("Invalid SSE event:", data)
                    continue

                if event.get("type") == "token":
                    print(event.get("content", ""), end="", flush=True)

                elif event.get("type") == "done":
                    print("\n\n--- Streaming Metrics ---")
                    print("TTFT:", event.get("ttft_ms"), "ms")
                    print(
                        "Total latency:",
                        event.get("total_latency_ms"),
                        "ms",
                    )
                    print(
                        "Total chunks:",
                        event.get("total_chunks"),
                    )

                elif event.get("type") == "error":
                    print("\nStreaming error:", event.get("message"))


if __name__ == "__main__":
    main()
