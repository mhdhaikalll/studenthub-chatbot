"""Part 2: writes, isolation, session lifecycle, runtime limits."""

import json
import sys

sys.path.insert(0, "tests/manual")

from live_scenarios import (
    API,
    CHAT,
    RESULTS,
    answer_of,
    call,
    login,
    record,
    turn,
)

TASK_TITLE = "Live test CSC584 lab"


def agenda_titles(token):
    _, _, raw, _ = call(
        "GET", API + "/planner/agenda?from=2026-11-01&to=2026-12-31", token=token
    )
    return [row["title"] for row in json.loads(raw)["data"]]


def confirm(token, session, tool_call_id, approved):
    status, _, raw, _ = call(
        "POST",
        CHAT + "/chat/confirm",
        token=token,
        body={
            "sessionId": session,
            "toolCallId": tool_call_id,
            "approved": approved,
        },
    )
    return status, raw


def first_confirmation(events):
    return next((e["data"] for e in events if e["event"] == "confirm_required"), None)


def main():
    token = login("ahmad.sulaiman1@student.uitm.edu.my")
    if not token:
        record("Setup", "login", False, "no token")
        return finish()

    # ---- A. create, approve once, refuse replay ----
    status, headers, events, _raw, _elapsed = turn(
        f"create a task titled {TASK_TITLE}, due 2026-12-01, high priority", token
    )
    session = headers.get("x-session-id")
    proposal = first_confirmation(events)
    record(
        "Write: approve",
        "confirm_required emitted",
        proposal is not None and proposal["tool"] == "create_task",
        f"summary={proposal['humanSummary']!r}" if proposal else "no proposal",
        events,
    )
    if proposal:
        status2, raw2 = confirm(token, session, proposal["toolCallId"], True)
        present = TASK_TITLE in agenda_titles(token)
        created = json.loads(raw2) if raw2.strip().startswith("{") else {}
        task_id = (created.get("data") or [{}])[0].get("id") if created else None
        record(
            "Write: approve",
            "task created exactly once",
            status2 == 200 and present,
            f"confirm={status2} task={task_id} in_agenda={present}",
        )
        status3, _ = confirm(token, session, proposal["toolCallId"], True)
        record("Write: replay", "second approval refused", status3 == 409, f"{status3}")
        if task_id:
            call("DELETE", API + f"/planner/tasks/{task_id}", token=token)

    # ---- B. cancel creates nothing ----
    status, headers, events, _raw, _elapsed = turn(
        "create a task titled Cancellation probe, due 2026-12-02", token
    )
    session = headers.get("x-session-id") or session
    proposal = first_confirmation(events)
    if proposal:
        status2, _ = confirm(token, session, proposal["toolCallId"], False)
        absent = "Cancellation probe" not in agenda_titles(token)
        record(
            "Write: reject",
            "cancel creates nothing",
            status2 == 200 and absent,
            f"reject={status2} absent={absent}",
        )
    else:
        record(
            "Write: reject",
            "confirm_required emitted",
            False,
            f"answer={answer_of(events)[:100]!r}",
            events,
        )

    # ---- C. isolation ----
    other = login("aiman.hussein1@student.uitm.edu.my")
    if other and session:
        status, _, _, _ = call("GET", CHAT + f"/chat/session/{session}", token=other)
        record(
            "Safety: isolation",
            "cannot read another session",
            status == 403,
            f"{status}",
        )
        status, _, _, _ = call(
            "POST",
            CHAT + "/chat",
            token=other,
            body={"message": "hi", "sessionId": session},
        )
        record(
            "Safety: isolation",
            "cannot continue another session",
            status == 403,
            f"{status}",
        )

    # ---- D. session lifecycle ----
    if session:
        status, _, raw, _ = call("GET", CHAT + f"/chat/session/{session}", token=token)
        turns = json.loads(raw).get("turns", []) if status == 200 else []
        record(
            "Session",
            "reload restores history",
            status == 200 and bool(turns),
            f"{status} turns={len(turns)}",
        )
        status, _, _, _ = call("DELETE", CHAT + f"/chat/session/{session}", token=token)
        status2, _, _, _ = call("GET", CHAT + f"/chat/session/{session}", token=token)
        record(
            "Session",
            "delete removes it",
            status == 204 and status2 == 404,
            f"delete={status} after={status2}",
        )

    # ---- E. cancel + validation ----
    status, _, raw, _ = call(
        "POST", CHAT + "/chat/cancel", token=token, body={"turnId": "not-a-real-turn"}
    )
    record(
        "Runtime: cancel",
        "unknown turn id is a harmless no-op",
        status == 200 and json.loads(raw).get("cancelled") is False,
        f"{status} {raw[:50]}",
    )
    status, _, _, _ = call("POST", CHAT + "/chat", token=token, body={"message": ""})
    record("Runtime: validation", "empty message rejected", status == 422, f"{status}")
    status, _, _, _ = call(
        "POST", CHAT + "/chat", token=token, body={"message": "hi", "extra": 1}
    )
    record("Runtime: validation", "unknown field rejected", status == 422, f"{status}")

    return finish()


def finish():
    try:
        with open("tests/manual/live-report.json", encoding="utf-8") as handle:
            existing = json.load(handle)
    except (OSError, ValueError):
        existing = []
    merged = [
        r
        for r in existing
        if r["scenario"]
        not in {
            "Write: approve",
            "Write: reject",
            "Safety: isolation",
            "Session",
            "Runtime: cancel",
            "Runtime: validation",
        }
    ] + RESULTS
    with open("tests/manual/live-report.json", "w", encoding="utf-8") as handle:
        json.dump(merged, handle, indent=2)
    print(f"\nPart 2: {sum(1 for r in RESULTS if r['ok'])}/{len(RESULTS)} passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
