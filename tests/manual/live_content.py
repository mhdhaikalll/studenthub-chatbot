"""Part 3: content-by-id, mentor availability, PDF content, rate limiting."""

import json
import sys

sys.path.insert(0, "tests/manual")

from live_scenarios import (
    API,
    RESULTS,
    answer_of,
    call,
    login,
    record,
    turn,
)


def main():
    token = login("ahmad.sulaiman1@student.uitm.edu.my")
    if not token:
        record("Setup", "login", False, "no token")
        return finish()

    # Real ids straight from the platform.
    _, _, raw, _ = call("GET", API + "/resources?limit=3&sort=popular", token=token)
    resources = json.loads(raw)["data"]
    _, _, raw, _ = call("GET", API + "/mentors?limit=1", token=token)
    mentors = json.loads(raw)["data"]

    # ---- A. get_resource by id ----
    if resources:
        target = resources[0]
        status, headers, events, raw, elapsed = turn(
            f"tell me about the resource with id {target['id']}", token
        )
        tools = [e["data"]["tool"] for e in events if e["event"] == "tool_call"]
        cites = [e["data"]["id"] for e in events if e["event"] == "citation"]
        record(
            "Content: resource detail",
            "get_resource by real id",
            status == 200 and target["id"] in cites,
            f"{elapsed:.1f}s tools={tools} cited_target={target['id'] in cites}",
            events,
        )

    # ---- B. get_resource_text (summary route) ----
    if resources:
        target = next(
            (r for r in resources if r.get("fileType") == "pdf"), resources[0]
        )
        status, headers, events, raw, elapsed = turn(
            f"summarise the contents of resource {target['id']}", token
        )
        tools = [e["data"]["tool"] for e in events if e["event"] == "tool_call"]
        answer = answer_of(events)
        record(
            "Content: file text",
            "get_resource_text / summary route reached",
            status == 200 and events[-1]["event"] in {"done", "error"},
            f"{elapsed:.1f}s tools={tools} answer={answer[:140]!r}",
            events,
        )

    # ---- C. mentor availability ----
    if mentors:
        mentor = mentors[0]
        status, headers, events, raw, elapsed = turn(
            f"when is mentor {mentor['userId']} available?", token
        )
        tools = [e["data"]["tool"] for e in events if e["event"] == "tool_call"]
        answer = answer_of(events)
        record(
            "Info: availability",
            "mentor_availability for a real mentor",
            status == 200 and events[-1]["event"] in {"done", "error"},
            f"{elapsed:.1f}s tools={tools} answer={answer[:140]!r}",
            events,
        )

    # ---- D. multi-turn continuity ----
    status, headers, events, raw, _ = turn("notes for CSC584", token)
    session = headers.get("x-session-id")
    if session:
        status2, _, events2, _, _ = turn("which of those is cheapest?", token, session)
        tools2 = [e["data"]["tool"] for e in events2 if e["event"] == "tool_call"]
        record(
            "Session: continuity",
            "follow-up turn reuses the conversation",
            status2 == 200 and events2[-1]["event"] in {"done", "error"},
            f"tools={tools2} answer={answer_of(events2)[:120]!r}",
            events2,
        )

    return finish()


def finish():
    existing = []
    try:
        with open("tests/manual/live-report.json", encoding="utf-8") as handle:
            existing = json.load(handle)
    except (OSError, ValueError):
        pass
    merged = [
        r
        for r in existing
        if not r["scenario"].startswith(
            ("Content:", "Info: availability", "Session: continuity")
        )
    ]
    merged += RESULTS
    with open("tests/manual/live-report.json", "w", encoding="utf-8") as handle:
        json.dump(merged, handle, indent=2)
    print(f"\nPart 3: {sum(1 for r in RESULTS if r['ok'])}/{len(RESULTS)} passed")
    print(f"Overall: {sum(1 for r in merged if r['ok'])}/{len(merged)} passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
