import sqlite3
import uuid
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from dotenv import load_dotenv
from google import genai
from google.genai import types

ROOT = Path("/mnt/d/CODE/Robot_Task")
DB = ROOT / "data" / "object_memory.db"

load_dotenv(ROOT / ".env")

GEMINI_API_KEY = __import__("os").getenv("GEMINI_API_KEY")
GEMINI_MODEL = __import__("os").getenv(
    "GEMINI_MODEL", "gemini-3.5-flash-lite"
)

gemini_client = (
    genai.Client(api_key=GEMINI_API_KEY)
    if GEMINI_API_KEY else None
)

app = FastAPI(
    title="Robot Task Commander API",
    description="Natural language task planning and robot memory API",
    version="1.0.0"
)

PLACES = {"home", "living_room", "kitchen", "bedroom"}

def connect():
    conn = sqlite3.connect(DB)
    conn.row_factory = sqlite3.Row
    return conn

def initialize():
    with connect() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS command_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                command TEXT NOT NULL,
                status TEXT NOT NULL,
                plan_id TEXT,
                created_at TEXT NOT NULL
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS plans (
                id TEXT PRIMARY KEY,
                command TEXT NOT NULL,
                actions TEXT NOT NULL,
                status TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)

        # Add performance metrics without deleting existing records.
        existing = {
            row["name"]
            for row in conn.execute("PRAGMA table_info(plans)").fetchall()
        }

        metric_columns = {
            "gemini_latency_ms": "REAL",
            "prompt_tokens": "INTEGER",
            "completion_tokens": "INTEGER",
            "total_tokens": "INTEGER",
            "execution_started_at": "TEXT",
            "execution_duration_ms": "REAL",
            "action_count": "INTEGER"
        }

        for column, data_type in metric_columns.items():
            if column not in existing:
                conn.execute(
                    f"ALTER TABLE plans ADD COLUMN {column} {data_type}"
                )

initialize()

class CommandRequest(BaseModel):
    command: str

class PlanAction(BaseModel):
    action: str
    place: Optional[str] = None
    description: Optional[str] = None
    seconds: Optional[int] = None
    text: Optional[str] = None


def validate_actions(actions):
    if not isinstance(actions, list) or not 1 <= len(actions) <= 10:
        raise ValueError("A plan must contain between 1 and 10 actions")

    for item in actions:
        if not isinstance(item, dict):
            raise ValueError("Each action must be an object")

        action = item.get("action")

        if action == "navigate_to":
            if set(item) != {"action", "place"}:
                raise ValueError("Invalid navigation action")
            if item["place"] not in PLACES:
                raise ValueError("Unknown place")

        elif action == "return_home":
            if set(item) != {"action"}:
                raise ValueError("Invalid return_home action")

        elif action == "wait":
            if set(item) != {"action", "seconds"}:
                raise ValueError("Invalid wait action")
            seconds = item["seconds"]
            if isinstance(seconds, bool) or not isinstance(seconds, int):
                raise ValueError("Wait duration must be an integer")
            if not 1 <= seconds <= 300:
                raise ValueError("Wait must be between 1 and 300 seconds")

        elif action == "find_object":
            if set(item) != {"action", "description"}:
                raise ValueError("Invalid find_object action")
            if not isinstance(item["description"], str) or not item["description"].strip():
                raise ValueError("Object description cannot be empty")
            if len(item["description"]) > 100:
                raise ValueError("Object description is too long")

        elif action == "report":
            fields = set(item) - {"action"}
            if len(fields) != 1 or not fields <= {"text", "query", "description"}:
                raise ValueError("Invalid report action")

            value = item.pop(fields.pop())
            if not isinstance(value, str) or not value.strip():
                raise ValueError("Report query cannot be empty")
            if len(value.strip()) > 200:
                raise ValueError("Report query is too long")

            item["text"] = value.strip()  # the executor always gets "text"

        else:
            raise ValueError("Unsupported action")

    return actions


def gemini_parse_command(command):
    """Parse a command and return validated actions with usage metrics."""

    if gemini_client is None:
        return None, None

    prompt = f"""
You are a command parser for a mobile robot.

Convert the user's command into a JSON action plan.

Allowed actions and exact formats:
1. Navigation:
   {{"action": "navigate_to", "place": "home"}}
   Allowed places: home, living_room, kitchen, bedroom

2. Return home:
   {{"action": "return_home"}}

3. Wait:
   {{"action": "wait", "seconds": 5}}
   Seconds must be an integer from 1 to 300.

4. Find an object:
   {{"action": "find_object", "description": "blue object"}}

5. Report (answer a question from the robot's object memory):
   {{"action": "report", "text": "Where was the red object last seen?"}}

Report rules:
- Questions about previously detected objects use "report".
- Questions about an object's colour, room or last-known location use "report".
- Put the user's question in "text". Never answer it, and never guess
  a colour, room, location or whether an object exists. The executor
  looks these up in the database.
- This also applies to unknown objects: keep the user's wording.
- Requests to travel somewhere use "navigate_to", not "report".

Rules:
- Return ONLY a JSON object in this format:
  {{"actions": [ ... ]}}
- Include between 1 and 10 actions.
- Split multi-step commands into separate actions in the correct order.
- Never invent places or actions.
- If the command is unclear, unsupported, or uses an unknown place,
  return {{"actions": []}}.
- Do not execute commands. Only create the plan.

User command: {command}
"""

    metrics = {
        "gemini_latency_ms": 0.0,
        "prompt_tokens": None,
        "completion_tokens": None,
        "total_tokens": None
    }
    token_fields = {
        "prompt_tokens": "prompt_token_count",
        "completion_tokens": "candidates_token_count",
        "total_tokens": "total_token_count"
    }
    contents = prompt

    # One request plus up to two correction retries
    for attempt in range(1, 4):
        started = time.perf_counter()
        try:
            response = gemini_client.models.generate_content(
                model=GEMINI_MODEL,
                contents=contents,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    temperature=0
                )
            )
        except Exception as error:
            # API failures are not invalid plans, so go to the fallback
            print("Gemini request failed:", str(error)[:300])
            break
        finally:
            # Latency and tokens are totals across all attempts
            metrics["gemini_latency_ms"] = round(
                metrics["gemini_latency_ms"]
                + (time.perf_counter() - started) * 1000, 2
            )

        usage = getattr(response, "usage_metadata", None)
        for key, field in token_fields.items():
            count = getattr(usage, field, None)
            if count is not None:
                metrics[key] = (metrics[key] or 0) + count

        try:
            data = json.loads(response.text)

            if not isinstance(data, dict) or set(data) != {"actions"}:
                raise ValueError('Expected only an "actions" key')

            # An empty list means Gemini rejected the command on purpose
            if data["actions"] == []:
                break

            return validate_actions(data["actions"]), metrics

        except (ValueError, TypeError) as error:
            print(f"Invalid Gemini plan (attempt {attempt}/3):", error)
            contents = (
                f"{prompt}\nYour previous response was invalid.\n"
                f"Response: {str(response.text)[:1000]}\n"
                f"Error: {error}\n"
                "Return a corrected JSON object that follows all the rules."
            )

    return None, metrics


def parse_command(command):
    text = command.lower().strip().rstrip(".?!")

    if not text:
        return None

    # Split only where a new command follows, so "colour and room" stays whole
    parts = re.split(
        r"(?:\s*(?:,|;|\band\b|\bthen\b))+\s*"
        r"(?=(?:please\s+)?(?:go|head|navigate|move|return|wait|find|"
        r"search|look|report|tell)\b)",
        text
    )

    actions = []

    for part in parts:
        part = re.sub(r"^(?:please|can you|could you)\s+", "", part.strip())

        if re.fullmatch(r"return(?: to)? home|(?:go|head)(?: back)? home", part):
            actions.append({"action": "return_home"})
            continue

        match = re.fullmatch(
            r"(?:go to|navigate to|move to|head to)\s+(?:the )?(.+)", part
        )
        if match:
            place = match.group(1).strip().replace(" ", "_")
            actions.append({"action": "navigate_to", "place": place})
            continue

        match = re.fullmatch(r"wait(?: for)?\s+(\d+)\s+seconds?", part)
        if match:
            actions.append({"action": "wait", "seconds": int(match.group(1))})
            continue

        # Check questions before "find", so "find out ..." is a report
        is_question = re.match(r"(?:what|which|when|did|have|do|is|are)\b", part)
        about_memory = re.search(
            r"\b(?:objects?|colou?r|room|seen|see|saw|detected|found|"
            r"location|red|green|blue)\b",
            part
        )
        if (re.match(r"(?:report|tell me|find out|where)\b", part)
                or (is_question and about_memory)):
            actions.append({"action": "report", "text": part})
            continue

        match = re.fullmatch(r"(?:find|search for|look for)\s+(.+)", part)
        if match and " and " not in match.group(1):
            actions.append({
                "action": "find_object",
                "description": match.group(1).strip()
            })
            continue

        return None

    try:
        return validate_actions(actions)
    except (ValueError, TypeError):
        return None


@app.get("/")
def home():
    return {
        "message": "Robot Task Commander API is running",
        "docs": "/docs"
    }


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/api/command")
def submit_command(request: CommandRequest):
    command = request.command.strip()

    if not command:
        raise HTTPException(status_code=400, detail="Command cannot be empty")

    actions, gemini_metrics = gemini_parse_command(command)
    parser_used = "gemini"

    if actions is None:
        actions = parse_command(command)
        parser_used = "rule_based"

    if actions is None:
        raise HTTPException(
            status_code=400,
            detail="Command unclear or invalid. Please specify a supported place or task."
        )

    plan_id = str(uuid.uuid4())
    now = datetime.now(timezone.utc).isoformat()

    with connect() as conn:
        metrics = gemini_metrics or {}

        conn.execute(
            """
            INSERT INTO plans (
                id, command, actions, status, created_at,
                gemini_latency_ms, prompt_tokens, completion_tokens,
                total_tokens
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                plan_id,
                command,
                json.dumps(actions),
                "pending_approval",
                now,
                metrics.get("gemini_latency_ms"),
                metrics.get("prompt_tokens"),
                metrics.get("completion_tokens"),
                metrics.get("total_tokens")
            )
        )
        conn.execute(
            """INSERT INTO command_history
            (command, status, plan_id, created_at)
            VALUES (?, ?, ?, ?)""",
            (command, "pending_approval", plan_id, now)
        )

    return {
        "plan_id": plan_id,
        "command": command,
        "actions": actions,
        "parser": parser_used,
        "status": "pending_approval",
        "message": "Plan created. Approval required before execution."
    }


@app.post("/api/plans/{plan_id}/approve")
def approve_plan(plan_id: str):
    with connect() as conn:
        plan = conn.execute(
            "SELECT * FROM plans WHERE id = ?", (plan_id,)
        ).fetchone()

        if not plan:
            raise HTTPException(status_code=404, detail="Plan not found")

        if plan["status"] != "pending_approval":
            raise HTTPException(
                status_code=409,
                detail=f"Cannot approve plan with status: {plan['status']}"
            )

        conn.execute(
            "UPDATE plans SET status = 'approved' WHERE id = ?",
            (plan_id,)
        )
        conn.execute(
            "UPDATE command_history SET status = 'approved' WHERE plan_id = ?",
            (plan_id,)
        )

    return {
        "plan_id": plan_id,
        "status": "approved",
        "message": "Plan approved. The ROS 2 executor will process it."
    }


@app.post("/api/plans/{plan_id}/cancel")
def cancel_plan(plan_id: str):
    with connect() as conn:
        plan = conn.execute(
            "SELECT * FROM plans WHERE id = ?", (plan_id,)
        ).fetchone()

        if not plan:
            raise HTTPException(status_code=404, detail="Plan not found")

        if plan["status"] in ("completed", "cancelled"):
            raise HTTPException(
                status_code=409,
                detail=f"Plan already {plan['status']}"
            )

        conn.execute(
            "UPDATE plans SET status = 'cancelled' WHERE id = ?",
            (plan_id,)
        )
        conn.execute(
            "UPDATE command_history SET status = 'cancelled' WHERE plan_id = ?",
            (plan_id,)
        )

    return {"plan_id": plan_id, "status": "cancelled"}


@app.get("/api/memory")
def get_memory(
    color: Optional[str] = None,
    room: Optional[str] = None,
    limit: int = 50
):
    limit = max(1, min(limit, 200))

    if color:
        color = color.strip().lower()
        if color not in {"red", "green", "blue"}:
            raise HTTPException(
                status_code=400,
                detail="Color must be red, green, or blue"
            )

    if room:
        room = room.strip().lower()
        if not room:
            room = None

    conditions = []
    parameters = []

    if color:
        conditions.append("color = ?")
        parameters.append(color)

    if room:
        conditions.append("LOWER(room) = ?")
        parameters.append(room)

    query = "SELECT * FROM detections"

    if conditions:
        query += " WHERE " + " AND ".join(conditions)

    query += " ORDER BY id DESC LIMIT ?"
    parameters.append(limit)

    try:
        with connect() as conn:
            rows = conn.execute(
                query, parameters
            ).fetchall()

    except sqlite3.OperationalError as error:
        if "no such table: detections" in str(error).lower():
            return {"count": 0, "detections": []}
        raise HTTPException(
            status_code=500,
            detail="Could not retrieve object memory"
        )

    return {
        "count": len(rows),
        "detections": [dict(row) for row in rows]
    }


@app.get("/api/history")
def get_history(limit: int = 50):
    limit = max(1, min(limit, 200))

    with connect() as conn:
        rows = conn.execute(
            """SELECT * FROM command_history
            ORDER BY id DESC LIMIT ?""",
            (limit,)
        ).fetchall()

    return {"count": len(rows), "history": [dict(row) for row in rows]}


@app.get("/api/plans/{plan_id}")
def get_plan(plan_id: str):
    with connect() as conn:
        plan = conn.execute(
            "SELECT * FROM plans WHERE id = ?", (plan_id,)
        ).fetchone()

    if not plan:
        raise HTTPException(status_code=404, detail="Plan not found")

    result = dict(plan)
    result["actions"] = json.loads(result["actions"])
    return result