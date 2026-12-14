"""Keyword-mode chatbot, live.

Checks behaviour, not just "did the request succeed":

- the search must never be described as partial (keyword mode is whole),
- a question about a course with no matching files must be answered honestly
  ("nothing found"), which is a correct outcome, not a failure,
- action words ("download") must not be treated as search terms.
"""

from __future__ import annotations

import asyncio
import json
import sys
import time

import httpx

CHAT = "http://127.0.0.1:4000"
API = "http://127.0.0.1:3000"
EMAIL = "ahmad.sulaiman1@student.uitm.edu.my"
PASSWORD = "Password123!"

# (kind, question, expectation)
#  found    -> the answer must cite at least one real result
#  empty    -> the answer may legitimately say nothing was found
#  personal -> answered from the caller's own data
QUESTIONS = [
    ("found", "notes for CSC584"),
    ("found", "show me anything tagged database"),
    ("found", "who can help me with databases?"),
    ("empty", "what CSC584 materials do you have about database normalisation?"),
    ("personal", "how many points do I have?"),
    ("found", "download the CSC584 notes for me"),
]

PARTIAL_WORDS = ("metadata-only", "partial search", "search is partial")


def parse(text: str) -> dict:
    events = []
    for frame in text.split("\n\n"):
        name = data = None
        for line in frame.splitlines():
            if line.startswith("event: "):
                name = line[7:]
            elif line.startswith("data: "):
                try:
                    data = json.loads(line[6:])
                except ValueError:
                    data = line[6:]
        if name:
            events.append({"event": name, "data": data})
    answer = ""
    for event in events:
        if event["event"] == "delta":
            if event["data"].get("replace"):
                answer = ""
            answer += event["data"].get("text", "")
    return {
        "tools": [e["data"].get("tool") for e in events if e["event"] == "tool_call"],
        "citations": [e["data"] for e in events if e["event"] == "citation"],
        "answer": answer,
        "terminal": events[-1]["event"] if events else "none",
        "code": events[-1]["data"].get("code") if events else None,
    }


async def main() -> int:
    async with httpx.AsyncClient(timeout=180) as http:
        token = (
            await http.post(
                f"{API}/auth/login", json={"email": EMAIL, "password": PASSWORD}
            )
        ).json()["accessToken"]
        headers = {"Authorization": f"Bearer {token}"}
        failures = 0

        for kind, question in QUESTIONS:
            started = time.time()
            response = await http.post(
                CHAT + "/chat", json={"message": question}, headers=headers
            )
            result = parse(response.text)
            elapsed = time.time() - started
            answer = result["answer"]
            lowered = answer.lower()

            problems: list[str] = []
            if result["terminal"] != "done":
                problems.append(f"terminal={result['terminal']}/{result['code']}")
            if any(word in lowered for word in PARTIAL_WORDS):
                problems.append("answer calls the search partial")
            if kind == "personal" and "10" not in answer:
                problems.append("did not report the real point balance")
            if kind == "found" and not result["citations"]:
                problems.append("no citations for a question that has results")
            if kind == "empty" and not answer.strip():
                problems.append("no answer at all")

            ok = not problems
            failures += 0 if ok else 1
            print(
                f"\n{'PASS' if ok else 'FAIL'} [{kind}] {question!r}  ({elapsed:.1f}s)"
            )
            for problem in problems:
                print(f"      ! {problem}")
            print(f"      tools={result['tools']} citations={len(result['citations'])}")
            print(f"      answer: {answer.replace(chr(10), ' ')[:200]}")

        print(f"\n{'ALL PASSED' if failures == 0 else f'{failures} FAILED'}")
        return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
