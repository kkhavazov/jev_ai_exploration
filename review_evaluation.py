"""Read, annotate, and compare benchmark reports without replacing predictions."""

from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time
from uuid import uuid4

from benchmark_jev_ai import ROOT, TASKS, RecordingClient, file_metadata, quality_metrics, run_task, validate_taxonomy

from sentiment_schema import is_scored_sentiment, validate_sentiment

RESULTS_DIR = ROOT / "data/jev_benchmarks"


def now():
    return datetime.now(timezone.utc).isoformat()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def vocabulary(report):
    return {"tags": [tag["id"] for tag in report["taxonomy"]["definitions"] if tag["enabled"]],
            "sentiment": (report["taxonomy"]["sentiment"] if is_scored_sentiment(report["taxonomy"]["sentiment"])
                          else list(report["taxonomy"]["sentiment"])), "pacing": list(report["taxonomy"]["pacing"])}


def validate_labels(report, labels):
    if not isinstance(labels, dict) or set(labels) != set(TASKS):
        raise ValueError("Label tags, sentiment, and pacing before saving.")
    values = labels["tags"]
    allowed = vocabulary(report)
    if (not isinstance(values, list) or not all(isinstance(v, str) for v in values)
            or len(values) != len(set(values)) or not set(values) <= set(allowed["tags"])):
        raise ValueError("Tags must be unique enabled IDs from this report's taxonomy.")
    validate_sentiment(labels["sentiment"], report["taxonomy"]["sentiment"])
    if not isinstance(labels["pacing"], str) or labels["pacing"] not in allowed["pacing"]:
        raise ValueError("Select a valid pacing.")


def validate_report(report):
    if not isinstance(report, dict) or report.get("schema_version") != 1:
        raise ValueError("Choose a schema-version 1 benchmark JSON.")
    if report.get("status") not in {"complete", "failed", "interrupted"}:
        raise ValueError("Choose a finished benchmark, not a dry run or a running file.")
    rows = report.get("results")
    if not isinstance(rows, list) or not rows:
        raise ValueError("This report has no reviews to evaluate.")
    validate_taxonomy(report["taxonomy"]["definitions"])
    if not all(report["taxonomy"].get(task) for task in ("sentiment", "pacing")):
        raise ValueError("The report is missing label definitions.")
    ids = set()
    allowed = vocabulary(report)
    for row in rows:
        if not all(isinstance(row.get(k), str) and row[k].strip()
                   for k in ("review_id", "book_id", "work_id", "text", "split")):
            raise ValueError("A review is missing its text or IDs.")
        if row["review_id"] in ids:
            raise ValueError(f"Duplicate review ID: {row['review_id']}")
        ids.add(row["review_id"])
        for task in TASKS:
            output = row.get(task) or {}
            if output.get("status") != "valid":
                continue
            prediction = output.get("prediction")
            if task == "tags":
                if (not isinstance(prediction, list) or not all(isinstance(v, str) for v in prediction)
                        or len(prediction) != len(set(prediction)) or not set(prediction) <= set(allowed[task])):
                    raise ValueError("Invalid tag prediction in the report.")
            elif task == "sentiment":
                validate_sentiment(prediction, report["taxonomy"]["sentiment"])
            elif not isinstance(prediction, str) or prediction not in allowed[task]:
                raise ValueError(f"Invalid {task} prediction in the report.")


def read_report(path):
    raw = Path(path).read_bytes()
    report = json.loads(raw.decode("utf-8-sig"))
    validate_report(report)
    return report, hashlib.sha256(raw).hexdigest()


def report_inventory():
    available, issues = [], []
    for path in sorted(RESULTS_DIR.glob("*.json"), reverse=True):
        try:
            report, _ = read_report(path)
            available.append({"path": path, "split": report["settings"]["split"],
                              "reviews": len(report["results"]), "status": report["status"],
                              "sentiment_version": (report["taxonomy"]["sentiment"]["version"]
                                                    if is_scored_sentiment(report["taxonomy"]["sentiment"])
                                                    else "legacy categorical")})
        except (OSError, ValueError, KeyError, TypeError) as error:
            issues.append({"file": path.name, "reason": str(error)})
    return available, issues


def find_review(report, review_id):
    return next((row for row in report["results"] if row["review_id"] == review_id.strip()), None)


def output_for(row, task):
    return row.get(task) or {"status": "not_recorded", "prediction": None}


def method_descriptor(report, row):
    def reported_value(task, field):
        value = output_for(row, task).get(field)
        if value is not None:
            return value
        # An interrupted/failed row still belongs to the configured run, rather
        # than becoming a new method simply because its response is missing.
        candidates = {output_for(item, task).get(field) for item in report["results"]}
        candidates.discard(None)
        return next(iter(candidates)) if len(candidates) == 1 else None

    config = {
        "provider": report["provider"], "model_requested": report["model_requested"],
        "models_reported": {task: reported_value(task, "model_reported") for task in TASKS},
        "modes": {task: reported_value(task, "mode") for task in TASKS},
        "taxonomy_hash": fingerprint(report["taxonomy"]),
        "prompt_hashes": {name: data["sha256"] for name, data in report["prompt_versions"].items()},
    }
    config["id"] = fingerprint(config)
    models = sorted({value for value in config["models_reported"].values() if value})
    config["label"] = f"{config['provider']} / {config['model_requested']} / {', '.join(models) or 'version unreported'} / {config['id'][:8]}"
    return config


def methods(report):
    """Use the first recorded attempt for each method/review, not its best retry."""
    grouped = {}
    for row in report["results"]:
        descriptor = method_descriptor(report, row)
        group = grouped.setdefault(descriptor["id"], {"method": descriptor, "rows": {}})
        group["rows"].setdefault(row["review_id"], row)
    for attempt in report.get("additional_evaluations", []):
        descriptor = attempt["method"]
        group = grouped.setdefault(descriptor["id"], {"method": descriptor, "rows": {}})
        group["rows"].setdefault(attempt["review_id"], attempt)
    return grouped


def compare_methods(report, selected_ids=None):
    grouped = methods(report)
    if selected_ids is not None:
        grouped = {key: value for key, value in grouped.items() if key in selected_ids}
    labels = {row["review_id"]: row["reference"] for row in report["results"] if row.get("reference")}
    comparison = {"policy": "Same labeled review IDs per task across selected methods; first attempt per method/review; failures yield no predictions.",
                  "split": report["settings"]["split"], "tasks": {}}
    for task, values in vocabulary(report).items():
        common = {review_id for review_id, reference in labels.items() if task in reference}
        for group in grouped.values():
            common &= set(group["rows"])
        if not grouped:
            common = set()
        metrics = []
        for group in grouped.values():
            rows = [{"review_id": rid, task: output_for(group["rows"][rid], task)} for rid in sorted(common)]
            metrics.append({"method": group["method"], "metrics": quality_metrics(rows, labels, task, values)})
        comparison["tasks"][task] = {"review_ids": sorted(common), "sample_size": len(common), "methods": metrics}
    return comparison


def refresh_quality(report):
    references = {row["review_id"]: row["reference"] for row in report["results"] if row.get("reference")}
    # Leave original timing, usage, predictions, and run metadata intact.
    if isinstance(report.get("summary"), dict):
        for task, values in vocabulary(report).items():
            task_summary = report["summary"].setdefault("tasks", {}).setdefault(task, {})
            rows = [{"review_id": row["review_id"], task: output_for(row, task)} for row in report["results"]]
            task_summary["quality"] = quality_metrics(rows, references, task, values)
    report["method_comparison"] = compare_methods(report)


def update_report(path, expected_version, change):
    """Serialize writers, check stale forms, back up original bytes, replace atomically."""
    path = Path(path).resolve(strict=True)
    if path.parent != RESULTS_DIR.resolve() or path.suffix != ".json":
        raise ValueError("Select a benchmark JSON in data/jev_benchmarks.")
    lock = path.with_suffix(".json.lock")
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as error:
        raise ValueError("This report is being saved elsewhere. Try again after that save finishes.") from error
    temp_path = None
    try:
        os.close(fd)
        original = path.read_bytes()
        if hashlib.sha256(original).hexdigest() != expected_version:
            raise ValueError("The report changed after you opened it. Reload it before saving; your changes were not applied.")
        report = json.loads(original.decode("utf-8-sig"))
        validate_report(report)
        report.setdefault("summary_before_human_evaluation", deepcopy(report.get("summary")))
        change(report)
        refresh_quality(report)
        report["evaluation_updated_at"] = now()
        payload = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        backup_dir = path.parent / ".history" / path.stem
        backup_dir.mkdir(parents=True, exist_ok=True)
        backup = backup_dir / f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')}_{uuid4().hex}.json"
        backup.write_bytes(original)
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, suffix=".tmp", delete=False) as handle:
            temp_path = Path(handle.name)
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        # Also notice an external editor that does not honor the app lock.
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected_version:
            raise ValueError("The report changed during saving. Reload and retry.")
        os.replace(temp_path, path)
        return read_report(path)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
        lock.unlink(missing_ok=True)


def save_reference(path, version, review_id, labels, reviewer, notes, predictions_seen):
    def change(report):
        validate_labels(report, labels)
        if not reviewer.strip():
            raise ValueError("Enter your name or initials.")
        row = find_review(report, review_id)
        if row is None:
            raise ValueError("Review ID is not in this benchmark.")
        history = report.setdefault("human_evaluations", {}).setdefault(review_id, [])
        history.append({"saved_at": now(), "reviewer": reviewer.strip(), "labels": deepcopy(labels),
                        "previous_reference": deepcopy(row.get("reference")), "notes": notes.strip(),
                        "predictions_seen_in_app": bool(predictions_seen)})
        row["reference"] = deepcopy(labels)
    return update_report(path, version, change)


def run_jev(report, review_id, model):
    """Run exactly the existing classifiers on review text, never on human labels."""
    from dotenv import load_dotenv
    from typesafe_sdk import RetryPolicy, TypeSafeAPIResponseValidationError, TypeSafeClient
    from jev_ai_scifi_tags import analyze_tags
    from sentiment import SENTIMENTS, analyze_sentiment
    from pacing import PACING, analyze_pacing

    row = find_review(report, review_id)
    if row is None or not model.strip():
        raise ValueError("Choose a review and enter the exact Jev model ID.")
    if report["taxonomy"]["sentiment"] != SENTIMENTS or report["taxonomy"]["pacing"] != PACING:
        raise ValueError("Saved label definitions differ from the current classifiers. Start a new benchmark for the current five-point sentiment scale; existing results retain their original definitions.")
    load_dotenv(ROOT / ".env")
    api_key = os.getenv("JEV_AI_KEY")
    if not api_key:
        raise ValueError("Set JEV_AI_KEY in the project's .env file.")
    # Freeze the old effective thresholds even if the application's default changed.
    tags = deepcopy(report["taxonomy"]["definitions"])
    for tag in tags:
        if tag["enabled"]:
            tag["threshold"] = report["taxonomy"]["thresholds"][tag["id"]]
    current_report = deepcopy(report)
    current_report["model_requested"] = model.strip()
    current_report["provider"] = "Jev AI"
    current_report["prompt_versions"] = {name: file_metadata(ROOT / name) for name in
                                          ("jev_ai_scifi_tags.py", "sentiment.py", "sentiment_schema.py", "pacing.py")}
    classifiers = {"tags": analyze_tags, "sentiment": analyze_sentiment, "pacing": analyze_pacing}
    attempt = {"attempt_id": uuid4().hex, "created_at": now(), "review_id": review_id,
               "text_sha256": hashlib.sha256(row["text"].encode()).hexdigest(),
               "prompt_versions": current_report["prompt_versions"], "source": "streamlit",
               "settings": {"concurrency": 1, "sdk_max_retries": 0, "http_timeout_seconds": 60}}
    started = time.perf_counter()
    with TypeSafeClient(api_key=api_key, model=model.strip(), timeout=60, retry=RetryPolicy(max_retries=0)) as client:
        recorder = RecordingClient(client)
        for task in TASKS:
            attempt[task] = run_task(task, row["text"], recorder, tags, classifiers, model.strip(),
                                     (ValueError, TypeSafeAPIResponseValidationError))
    attempt["latency_seconds"] = time.perf_counter() - started
    current_report["results"] = [attempt]
    attempt["method"] = method_descriptor(current_report, attempt)
    return attempt


def save_attempts(path, version, attempts):
    def change(report):
        saved = report.setdefault("additional_evaluations", [])
        known_ids = {row["attempt_id"] for row in saved}
        for attempt in attempts:
            row = find_review(report, attempt["review_id"])
            if row is None or hashlib.sha256(row["text"].encode()).hexdigest() != attempt["text_sha256"]:
                raise ValueError("The attempt does not match a review in this benchmark.")
            if attempt["attempt_id"] not in known_ids:
                saved.append(deepcopy(attempt))
                known_ids.add(attempt["attempt_id"])
    return update_report(path, version, change)


def import_attempts(target, source, source_name):
    """Import matching predictions, never another method's human references."""
    validate_report(source)
    def definitions(report):
        return {"tags": sorted([{key: tag[key] for key in ("id", "name", "description")}
                                for tag in report["taxonomy"]["definitions"] if tag["enabled"]], key=lambda tag: tag["id"]),
                "sentiment": report["taxonomy"]["sentiment"], "pacing": report["taxonomy"]["pacing"]}
    if definitions(target) != definitions(source):
        raise ValueError("Both methods must use the same tag IDs and label definitions.")
    source_hash = fingerprint(source)
    attempts = []
    for row in source["results"]:
        existing = find_review(target, row["review_id"])
        if existing is None:
            continue
        if any(existing[key] != row[key] for key in ("text", "book_id", "work_id", "split")):
            raise ValueError(f"Text or book/split mismatch for review {row['review_id']}.")
        attempts.append({"attempt_id": fingerprint([source_hash, row["review_id"]]),
                         "created_at": now(), "review_id": row["review_id"],
                         "text_sha256": hashlib.sha256(row["text"].encode()).hexdigest(),
                         "method": method_descriptor(source, row),
                         "source": {"file": Path(source_name).name, "sha256": source_hash},
                         "prompt_versions": source["prompt_versions"], "taxonomy": source["taxonomy"],
                         "settings": source["settings"], "latency_seconds": row.get("latency_seconds"),
                         **{task: deepcopy(output_for(row, task)) for task in TASKS}})
    if not attempts:
        raise ValueError("The imported benchmark has no matching review IDs.")
    return attempts
