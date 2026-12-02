"""Prepare the OSF Tutoring Chat Log Dataset for sim_student.

The source dataset stores messages, session metadata, and problem metadata in
separate CSV files.  This script joins them into the repository's canonical
dialogue format and creates deterministic student-level train/val/test splits.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
from collections import Counter, defaultdict
from html.parser import HTMLParser
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source",
        type=Path,
        default=Path("data/raw/tutoring_chat"),
        help="Directory containing the raw tutoring-chat CSV files",
    )
    parser.add_argument(
        "--action-logs",
        type=Path,
        default=None,
        help=(
            "Optional action_logs.csv path. Defaults to <source>/action_logs.csv; "
            "action logs are auxiliary raw data and are not joined into turns."
        ),
    )
    parser.add_argument("--output", type=Path, default=Path("data"))
    parser.add_argument("--seed", type=int, default=221)
    return parser.parse_args()


def clean_text(value: object) -> str:
    if pd.isna(value):
        return ""
    return str(value).replace("\r", " ").replace("\n", " ").strip()


class QuestionHTMLParser(HTMLParser):
    """Convert question HTML to readable text without losing block structure."""

    BLOCK_TAGS = {
        "address", "article", "aside", "blockquote", "div", "dl", "dt", "dd",
        "h1", "h2", "h3", "h4", "h5", "h6", "li", "ol", "p", "pre", "section",
        "table", "tbody", "td", "tfoot", "th", "thead", "tr", "ul",
    }

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.skip_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        if tag in {"script", "style"}:
            self.skip_depth += 1
            return
        if self.skip_depth:
            return
        if tag == "br" or tag in self.BLOCK_TAGS:
            self.parts.append("\n")
        if tag == "img":
            alt = dict(attrs).get("alt")
            if alt:
                self.parts.append(f"[Image: {alt}]")

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag in {"script", "style"}:
            self.skip_depth = max(0, self.skip_depth - 1)
            return
        if not self.skip_depth and tag in self.BLOCK_TAGS:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self.skip_depth:
            self.parts.append(data)

    def text(self) -> str:
        text = "".join(self.parts).replace("\r", "\n").replace("\xa0", " ")
        lines = []
        for line in text.split("\n"):
            line = re.sub(r"[ \t]+", " ", line).strip()
            if line:
                lines.append(line)
        return "\n".join(lines)


def clean_question_html(value: object) -> str:
    """Keep question meaning while removing presentation-only HTML markup."""
    if pd.isna(value):
        return ""
    parser = QuestionHTMLParser()
    parser.feed(str(value))
    parser.close()
    return parser.text()


def normalize_id(value: object) -> str:
    """Normalize CSV identifiers such as ``426916`` and ``426916.0``."""
    value = clean_text(value)
    try:
        number = float(value)
        if number.is_integer():
            return str(int(number))
    except (TypeError, ValueError):
        pass
    return value


def to_timestamp(value: object) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def summarize_actions(actions: list[tuple[float, str]]) -> dict:
    actions = sorted(actions, key=lambda item: item[0])
    if not actions:
        return {
            "action_count": 0,
            "action_counts": {},
            "action_sequence": [],
            "first_action": None,
            "last_action": None,
            "duration_seconds": 0.0,
        }
    counts = Counter(action for _, action in actions)
    return {
        "action_count": len(actions),
        "action_counts": dict(sorted(counts.items())),
        "action_sequence": [action for _, action in actions],
        "first_action": actions[0][1],
        "last_action": actions[-1][1],
        "duration_seconds": round(actions[-1][0] - actions[0][0], 3),
    }


def build_action_features(source: Path, requests: pd.DataFrame) -> dict[str, dict]:
    """Aggregate action logs into leakage-safe per-session features.

    ``history`` contains actions by the same student before tutoring starts.
    ``current_problem`` contains actions for the requested problem during the
    tutoring interval.  The raw action log has no session_id, so the latter is
    matched using student/assignment/problem IDs and request timestamps.
    """
    action_path = source / "action_logs.csv"
    if not action_path.is_file():
        return {}

    request_info = {}
    students = set()
    for _, row in requests.iterrows():
        session_id = str(row["session_id"])
        student_id = normalize_id(row.get("student_id"))
        students.add(student_id)
        request_info[session_id] = {
            "student_id": student_id,
            "assignment_id": normalize_id(row.get("assignment_id")),
            "problem_id": normalize_id(row.get("problem_id")),
            "start": to_timestamp(row.get("tutoring_start_time")),
            "end": to_timestamp(row.get("tutoring_end_time")),
        }

    actions_by_student: dict[str, list[tuple[float, str, str, str, str]]] = defaultdict(list)
    with action_path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        required = {"student_id", "assignment_id", "problem_id", "timestamp", "action"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing action log columns: {', '.join(sorted(missing))}")
        for row in reader:
            student_id = normalize_id(row.get("student_id"))
            if student_id not in students:
                continue
            timestamp = to_timestamp(row.get("timestamp"))
            if timestamp is None:
                continue
            actions_by_student[student_id].append(
                (
                    timestamp,
                    clean_text(row.get("action")),
                    normalize_id(row.get("assignment_id")),
                    normalize_id(row.get("problem_id")),
                    normalize_id(row.get("sequence_id")),
                )
            )

    features = {}
    for session_id, info in request_info.items():
        student_actions = sorted(actions_by_student.get(info["student_id"], []))
        history = [(ts, action) for ts, action, *_ in student_actions if info["start"] is None or ts < info["start"]]
        current = [
            (ts, action)
            for ts, action, assignment_id, problem_id, _ in student_actions
            if assignment_id == info["assignment_id"]
            and problem_id == info["problem_id"]
            and (info["start"] is None or ts >= info["start"])
            and (info["end"] is None or ts <= info["end"])
        ]
        features[session_id] = {
            "history": summarize_actions(history),
            "current_problem": summarize_actions(current),
        }
    return features


def build_dialogues(source: Path) -> pd.DataFrame:
    messages = pd.read_csv(source / "chat_message_logs.csv")
    requests = pd.read_csv(source / "chat_request_logs.csv")
    problems = pd.read_csv(source / "problem_details.csv")
    sequences = pd.read_csv(source / "sequence_details.csv")

    messages["user"] = messages["user"].str.upper()
    messages["timestamp"] = pd.to_numeric(messages["timestamp"], errors="coerce")
    messages = messages.sort_values(["session_id", "timestamp"])

    sessions = messages.groupby("session_id", sort=False)
    request_by_session = requests.drop_duplicates("session_id").set_index("session_id")
    problem_by_id = problems.drop_duplicates("problem_id").set_index("problem_id")
    sequence_by_id = sequences.drop_duplicates("sequence_id").set_index("sequence_id")
    action_features = build_action_features(source, requests)

    records = []
    for session_id, group in sessions:
        if session_id not in request_by_session.index:
            continue
        request = request_by_session.loc[session_id]
        problem_id = request.get("problem_id")
        problem = problem_by_id.loc[problem_id] if problem_id in problem_by_id.index else None
        sequence_id = request.get("sequence_id")
        sequence = sequence_by_id.loc[sequence_id] if sequence_id in sequence_by_id.index else None

        turns = []
        for _, row in group.iterrows():
            user = clean_text(row["user"])
            role = "tutor" if user == "TUTOR" else "student"
            content = clean_text(row["message"])
            if not content:
                continue
            if turns and turns[-1]["role"] == role:
                turns[-1]["content"] += " " + content
            else:
                turns.append({"role": role, "content": content})
        if not turns or not any(turn["role"] == "student" for turn in turns):
            continue

        question_html = str(problem["problem_html"]).strip() if problem is not None and not pd.isna(problem["problem_html"]) else ""
        question = clean_question_html(question_html)
        skill_code = clean_text(problem["problem_skill_code"]) if problem is not None else ""
        skill_description = clean_text(problem["problem_skill_description"]) if problem is not None else ""
        subject = skill_code or skill_description
        sequence_name = clean_text(sequence["sequence_name"]) if sequence is not None else ""

        records.append(
            {
                "key": str(session_id),
                "session_id": str(session_id),
                "studentID": request.get("student_id"),
                "tutorID": request.get("tutor_id"),
                "QuestionID": problem_id,
                "InterventionId": request.get("assignment_id"),
                "sequence_id": sequence_id,
                "question": question,
                "question_html": question_html,
                "subjects": json.dumps([subject] if subject else [], ensure_ascii=False),
                "sequence_name": sequence_name,
                "turns": json.dumps(turns, ensure_ascii=False),
                "action_features": json.dumps(
                    action_features.get(
                        str(session_id),
                        {"history": summarize_actions([]), "current_problem": summarize_actions([])},
                    ),
                    ensure_ascii=False,
                ),
            }
        )

    return pd.DataFrame(records)


def find_action_logs(source: Path, action_logs: Path | None) -> Path | None:
    """Find optional action logs without joining them into dialogue turns."""
    candidate = action_logs or (source / "action_logs.csv")
    if candidate.exists():
        return candidate
    if candidate.is_symlink():
        print(f"Warning: action log symlink is broken: {candidate}")
    else:
        print(f"Warning: action log not found (optional): {candidate}")
    return None


def main() -> None:
    args = parse_args()
    required_files = [
        "chat_message_logs.csv",
        "chat_request_logs.csv",
        "problem_details.csv",
        "sequence_details.csv",
    ]
    missing = [name for name in required_files if not (args.source / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Missing required raw file(s) in {args.source}: {', '.join(missing)}"
        )
    action_logs = find_action_logs(args.source, args.action_logs)
    dialogues = build_dialogues(args.source)
    if dialogues.empty:
        raise RuntimeError("No dialogue with a student turn was found")

    # Split by student, preventing the same student from appearing in multiple splits.
    students = list(dialogues["studentID"].dropna().unique())
    random.Random(args.seed).shuffle(students)
    n_train = int(len(students) * 0.8)
    n_val = int(len(students) * 0.1)
    train_students = set(students[:n_train])
    val_students = set(students[n_train : n_train + n_val])

    split_names = {
        "train": train_students,
        "val": val_students,
        "test": set(students) - train_students - val_students,
    }
    out_dir = args.output / "annotated" / "tutoring_chat"
    out_dir.mkdir(parents=True, exist_ok=True)
    (args.output / "overgenerated" / "tutoring_chat").mkdir(parents=True, exist_ok=True)
    (args.output / "raw" / "tutoring_chat").mkdir(parents=True, exist_ok=True)

    for split, split_students in split_names.items():
        part = dialogues[dialogues["studentID"].isin(split_students)]
        part.to_csv(out_dir / f"{split}.csv", index=False)

    manifest = {
        "source": str(args.source),
        "action_logs": str(action_logs) if action_logs else None,
        "action_logs_used_as_features": bool(action_logs),
        "dataset": "tutoring_chat",
        "seed": args.seed,
        "dialogues": len(dialogues),
        "students": len(students),
        "splits": {split: int(sum(dialogues["studentID"].isin(ids))) for split, ids in split_names.items()},
    }
    (args.output / "tutoring_chat_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
