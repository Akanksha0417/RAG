
import os
import getpass
import requests

BASE_URL = "http://localhost:8000"

QUESTIONS = [
    "What is the primary purpose of the API service?",
    "How are user passwords stored securely?",
    "What is the expiry time of a JWT access token?",
    "Which API endpoints require a bearer token?",
    "How does Redis cache handle user profile updates and deletions?",
    "What information does the RequestLog audit?",
    "Which file formats are supported for document uploads?",
    "What are the document chunk size and overlap settings?",
    "How does the RAG system prevent hallucinations when information is missing from the context?",
    "What is the current NVIDIA stock price?",
]


def main():
    email = os.getenv("RAG_EVAL_EMAIL") or input("Enter your account email: ")
    password = os.getenv("RAG_EVAL_PASSWORD") or getpass.getpass(
        "Enter your account password: "
    )

    # Log in
    try:
        login_response = requests.post(
            f"{BASE_URL}/login",
            data={
                "username": email,
                "password": password,
            },
            timeout=30,
        )
        login_response.raise_for_status()
    except requests.RequestException as error:
        print("Login failed:", error)
        return

    token = login_response.json()["access_token"]

    headers = {
        "Authorization": f"Bearer {token}",
    }

    print("\nStarting Lab 11 RAG evaluation...\n")

    successful = 0

    for number, question in enumerate(QUESTIONS, start=1):
        print(f"Question {number}/10: {question}")

        try:
            response = requests.post(
                f"{BASE_URL}/rag/ask",
                headers=headers,
                json={
                    "question": question,
                    "top_k": 3,
                    "min_similarity": 0.30,
                    "use_cache": False,
                },
                timeout=180,
            )

            if response.status_code == 200:
                result = response.json()
                answer = result.get("answer", "No answer returned")
                print("Answer:", answer[:300])
                successful += 1
            else:
                print("Request failed:", response.status_code)
                print(response.text[:500])

        except requests.RequestException as error:
            print("Request error:", error)

        print("-" * 60)

    print("\nEvaluation requests completed.")
    print(f"Successful requests: {successful}/10")

    # Retrieve saved evaluation logs.
    print("\nChecking saved evaluation records...")

    try:
        eval_response = requests.get(
            f"{BASE_URL}/rag/evals",
            headers=headers,
            timeout=30,
        )
        eval_response.raise_for_status()

        eval_data = eval_response.json()

        print("Total saved evaluations:", eval_data["total_evaluations"])
        print(
            "Average relevance score:",
            eval_data["average_relevance_score"],
        )

    except requests.RequestException as error:
        print("Could not retrieve evaluation logs:", error)


if __name__ == "__main__":
    main()
