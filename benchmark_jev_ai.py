"""Benchmark the existing Jev classifiers; see Agent/benchmark.md for the protocol."""

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import random
import statistics
import time

from sentiment_schema import is_scored_sentiment, validate_sentiment

ROOT = Path(__file__).resolve().parent
TASKS = ("tags", "sentiment", "pacing")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def file_metadata(path):
    return {
        "path": str(path.resolve()), "bytes": path.stat().st_size,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def sample_reviews(eligible, seed, *, limit=None, reviews_per_book=None):
    """Sample by work, with stable independent randomness for each book."""
    if reviews_per_book is not None:
        if reviews_per_book <= 0 or limit is not None:
            raise ValueError("reviews_per_book must be positive and cannot be combined with limit.")
        by_work = defaultdict(list)
        for row in eligible:
            by_work[row["work_id"]].append(row)
        selected = []
        for work_id in sorted(by_work):
            rows = sorted(by_work[work_id], key=lambda row: row["review_id"])
            selected.extend(random.Random(f"{seed}:{work_id}").sample(rows, min(reviews_per_book, len(rows))))
        return selected
    if limit is not None and limit < 0:
        raise ValueError("limit must be nonnegative.")
    rows = sorted(eligible, key=lambda row: row["review_id"])
    return random.Random(seed).sample(rows, min(limit, len(rows))) if limit else rows


def load_reviews(directory, split, limit, seed, reviews_per_book=None):
    """Validate the existing work manifest and deduplicate before sampling."""
    manifest = {}
    work_splits = {}
    with (directory / "editions_manifest.csv").open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            book, work, assigned = (row.get(key, "") for key in ("book_id", "work_id", "split"))
            if not book or not work or assigned not in {"train", "dev", "test"}:
                raise ValueError("Invalid edition-to-work-to-split manifest.")
            if book in manifest and manifest[book] != (work, assigned):
                raise ValueError(f"Conflicting edition mapping: {book}")
            if work in work_splits and work_splits[work] != assigned:
                raise ValueError(f"Work appears in multiple splits: {work}")
            manifest[book] = (work, assigned)
            work_splits[work] = assigned

    audit, by_id, conflicts = [], {}, set()
    rows_read = 0
    with (directory / "english_reviews.jsonl").open(encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, 1):
            rows_read += 1
            row = None
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError("Review must be an object.")
                for key in ("review_id", "book_id", "work_id", "text"):
                    if not isinstance(row.get(key), str) or not row[key].strip():
                        raise ValueError(f"Missing or empty {key}.")
                if manifest.get(row["book_id"]) != (row["work_id"], row.get("split")):
                    raise ValueError("Review does not match the edition manifest.")
                if row.get("language") != "en":
                    raise ValueError("Review is not screened as English.")
            except ValueError as error:
                audit.append({"line": line_number, "status": "invalid_input", "error": str(error)})
                # Do not let an invalid duplicate leave an earlier ID eligible.
                if isinstance(row, dict) and isinstance(row.get("review_id"), str):
                    conflicts.add(row["review_id"])
                continue
            review_id = row["review_id"]
            record = {key: row[key] for key in ("review_id", "book_id", "work_id", "split", "text")}
            if review_id in by_id:
                conflict = record != by_id[review_id]
                if conflict:
                    conflicts.add(review_id)
                audit.append({"line": line_number, "review_id": review_id,
                              "status": "conflicting_id" if conflict else "duplicate_id"})
            else:
                by_id[review_id] = record

    reviews, seen_text = [], {}
    for review_id, row in by_id.items():
        if review_id in conflicts:
            audit.append({"review_id": review_id, "status": "excluded_conflicting_id"})
            continue
        normalized = " ".join(row["text"].casefold().split())
        if normalized in seen_text:
            audit.append({"review_id": review_id, "status": "duplicate_text",
                          "kept_review_id": seen_text[normalized]})
            continue
        seen_text[normalized] = review_id
        reviews.append(row)
    counts = dict(Counter(row["split"] for row in reviews))
    eligible = sorted((row for row in reviews if row["split"] == split), key=lambda row: row["review_id"])
    if not eligible:
        raise ValueError(f"No eligible reviews in split {split!r}; available: {counts}. Splits are not reassigned.")
    selected = sample_reviews(eligible, seed, limit=limit, reviews_per_book=reviews_per_book)
    eligible_counts = Counter(row["work_id"] for row in eligible)
    selected_counts = Counter(row["work_id"] for row in selected)
    return selected, audit, {"rows_read": rows_read, "deduplicated_by_split": counts,
                             "eligible": len(eligible), "selected": len(selected),
                             "sampling_unit": "work_id" if reviews_per_book is not None else "review",
                             "reviews_per_book": reviews_per_book,
                             "per_work": {work: {"split": assigned, "included_split": assigned == split,
                                                 "eligible": eligible_counts[work], "selected": selected_counts[work]}
                                          for work, assigned in sorted(work_splits.items())},
                             "excluded_review_ids": sorted(conflicts)}


def validate_taxonomy(tags):
    if not isinstance(tags, list) or not tags:
        raise ValueError("The application taxonomy must be a nonempty array.")
    ids, names = set(), set()
    for tag in tags:
        if not isinstance(tag, dict) or type(tag.get("enabled")) is not bool:
            raise ValueError("Each tag needs a boolean enabled field.")
        for key in ("id", "name", "description"):
            if not isinstance(tag.get(key), str) or not tag[key].strip():
                raise ValueError(f"Each tag needs a nonempty {key}.")
        if tag["id"] in ids or tag["name"] in names:
            raise ValueError("Tag IDs and names must be unique.")
        ids.add(tag["id"])
        names.add(tag["name"])
        threshold = tag.get("threshold")
        if threshold is not None and (isinstance(threshold, bool) or
                not isinstance(threshold, (int, float)) or not 0 <= threshold <= 1):
            raise ValueError(f"Invalid threshold for {tag['name']}.")
    if not any(tag["enabled"] for tag in tags):
        raise ValueError("Enable at least one tag for the benchmark.")


def load_labels(path, tag_ids, sentiments, pacing):
    """Read human references separately; never send these to the model."""
    if path is None:
        return {}
    labels = {}
    with path.open(encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, 1):
            row = json.loads(line)
            if not isinstance(row, dict) or not isinstance(row.get("review_id"), str) or not row["review_id"].strip():
                raise ValueError(f"Invalid reference ID on line {line_number}.")
            if row["review_id"] in labels:
                raise ValueError(f"Duplicate reference ID: {row['review_id']}")
            if not any(task in row for task in TASKS):
                raise ValueError(f"No reference labels on line {line_number}.")
            if "tags" in row:
                values = row["tags"]
                if (not isinstance(values, list) or not all(isinstance(v, str) for v in values)
                        or len(values) != len(set(values)) or not set(values) <= tag_ids):
                    raise ValueError(f"Invalid reference tags on line {line_number}; use enabled application tag IDs.")
            if "sentiment" in row:
                validate_sentiment(row["sentiment"], sentiments)
            if "pacing" in row and (not isinstance(row["pacing"], str) or row["pacing"] not in pacing):
                raise ValueError(f"Invalid reference pacing on line {line_number}.")
            labels[row["review_id"]] = {task: row[task] for task in TASKS if task in row}
    return labels


class RecordingClient:
    """Expose the SDK response metadata without changing classifier signatures."""

    def __init__(self, client):
        self.client = client
        self.response = None

    def system_one(self, **kwargs):
        self.response = self.client.system_one(**kwargs)
        return self.response


def run_task(task, text, client, tags, classifiers, model, invalid_errors):
    client.response = None
    result = {
        "provider": "Jev AI", "model_requested": model, "model_reported": None,
        "mode": {"tags": "independent_noul", "sentiment": "ordinal_choice_and_noul", "pacing": "choice"}[task],
        "status": "failed", "prediction": None, "raw_scores": None,
        "latency_seconds": None, "retries": 0, "token_counts": None,
        "cost": None, "error": None,
    }
    started = time.perf_counter()
    try:
        if task == "tags":
            names, scores = classifiers[task](text, tags, client)
            name_to_id = {tag["name"]: tag["id"] for tag in tags if tag["enabled"]}
            result["prediction"] = [name_to_id[name] for name in names]
            result["tag_names"] = names
        else:
            result["prediction"], scores = classifiers[task](text, client)
        result.update(status="valid", raw_scores=scores)
    except invalid_errors as error:
        result.update(status="invalid_output", error={"type": type(error).__name__, "message": str(error)})
    except Exception as error:
        result["error"] = {"type": type(error).__name__, "message": str(error)}
    finally:
        result["latency_seconds"] = time.perf_counter() - started
        if client.response is not None:
            result["model_reported"] = client.response.model
            result["token_counts"] = client.response.usage.model_dump(mode="json")
    return result


def latency_summary(values):
    values = [value for value in values if value is not None]
    if not values:
        return {"sample_size": 0, "median_seconds": None, "p95_seconds": None}
    ordered = sorted(values)
    return {"sample_size": len(values), "median_seconds": statistics.median(values),
            "p95_seconds": ordered[math.ceil(0.95 * len(values)) - 1]}


def prf(tp, fp, fn):
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {"precision": precision, "recall": recall,
            "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
            "positive_support": tp + fn}


def quality_metrics(results, labels, task, vocabulary):
    paired = [row for row in results if task in labels.get(row["review_id"], {})]
    if not paired:
        return None
    if task == "sentiment" and is_scored_sentiment(vocabulary):
        return sentiment_metrics(paired, labels, vocabulary)
    counts = {label: [0, 0, 0] for label in vocabulary}
    correct = valid = 0
    for row in paired:
        expected = labels[row["review_id"]][task]
        output = row[task]
        ok = output["status"] == "valid"
        valid += ok
        actual = output["prediction"] if ok else ([] if task == "tags" else None)
        correct += ok and (set(actual) == set(expected) if task == "tags" else actual == expected)
        actual_set = set(actual) if task == "tags" else ({actual} if ok else set())
        expected_set = set(expected) if task == "tags" else {expected}
        for label in vocabulary:
            counts[label][0] += label in actual_set and label in expected_set
            counts[label][1] += label in actual_set and label not in expected_set
            counts[label][2] += label not in actual_set and label in expected_set
    per_label = {label: prf(*values) for label, values in counts.items()}
    return {
        "reference_count": len(paired), "valid_count": valid, "coverage": valid / len(paired),
        "micro": prf(*(sum(values[i] for values in counts.values()) for i in range(3))),
        "macro_f1": statistics.mean(value["f1"] for value in per_label.values()),
        "macro_policy": "All configured labels; undefined precision/recall/F1 are zero.",
        "per_label": per_label,
        "exact_match_accuracy" if task == "tags" else "accuracy": correct / len(paired),
        "failure_policy": "Invalid/failed outputs contribute no predicted labels and count as incorrect in accuracy.",
    }


def sentiment_metrics(paired, labels, definitions):
    """Score ordinal polarity and mixedness separately; failures remain in denominators."""
    component_metrics = {}
    errors = []
    joint_correct = 0
    for row in paired:
        expected = labels[row["review_id"]]["sentiment"]
        validate_sentiment(expected, definitions)
        output = row["sentiment"]
        if output["status"] == "valid":
            actual = output["prediction"]
            validate_sentiment(actual, definitions)
            errors.append(abs(actual["score"] - expected["score"]))
            joint_correct += actual == expected
    for component, values in (("score", list(definitions["scores"])), ("mixed", ["false", "true"])):
        rows, references = [], {}
        for row in paired:
            rid, output = row["review_id"], row["sentiment"]
            references[rid] = {"sentiment": str(labels[rid]["sentiment"][component]).lower()}
            rows.append({"review_id": rid, "sentiment": {
                "status": output["status"],
                "prediction": str(output["prediction"][component]).lower() if output["status"] == "valid" else None,
            }})
        component_metrics[component] = quality_metrics(rows, references, "sentiment", values)
    metrics = component_metrics["score"]
    metrics.update(
        score_accuracy=metrics["accuracy"],
        accuracy=joint_correct / len(paired),
        accuracy_definition="Both score and mixed flag must match the reference.",
        classification_metrics_definition="Top-level precision, recall, F1 and per_label describe the five polarity scores.",
        mixed_accuracy=component_metrics["mixed"]["accuracy"],
        mixed_metrics=component_metrics["mixed"],
        mean_absolute_error=statistics.mean(errors) if errors else None,
        mae_count=len(errors),
        mae_policy="Mean absolute score error on valid labeled outputs only (0 to 4); inspect coverage alongside MAE.",
    )
    return metrics


def summarize(results, labels, vocabularies):
    summary = {"attempted_reviews": len(results),
               "review_latency": latency_summary([row["latency_seconds"] for row in results]),
               "cost_per_1000_attempted_reviews": None, "currency": None,
               "pricing_basis": "Not supplied; costs are not estimated.", "tasks": {}}
    for task in TASKS:
        statuses = Counter(row[task]["status"] for row in results)
        summary["tasks"][task] = {
            "statuses": {status: statuses[status] for status in ("valid", "invalid_output", "failed", "interrupted")},
            "coverage": statuses["valid"] / len(results) if results else None,
            "latency": latency_summary([row[task]["latency_seconds"] for row in results]),
            "quality": quality_metrics(results, labels, task, vocabularies[task]),
        }
    return summary


def save_report(path, report):
    """Checkpoint a complete JSON document atomically after each review."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/verified_work_reviews")
    parser.add_argument("--output", type=Path, help="New JSON file; existing files are never overwritten.")
    parser.add_argument("--split", choices=("train", "dev", "test"), default="dev")
    sampling = parser.add_mutually_exclusive_group()
    sampling.add_argument("--reviews-per-book", type=int,
                          help="Maximum reviews per work in the selected split (default: 10).")
    sampling.add_argument("--limit", type=int, help="Use a total sample size instead; 0 selects the whole split.")
    parser.add_argument("--seed", type=int, default=42, help="Sampling seed; does not change work splits.")
    parser.add_argument("--model", default="jev-latest", help="Exact Jev model identifier to request.")
    parser.add_argument("--labels", type=Path, help="Separate JSONL human references, keyed by review_id.")
    parser.add_argument("--timeout", type=float, default=60, help="SDK HTTP timeout in seconds.")
    parser.add_argument("--dry-run", action="store_true", help="Validate inputs and save a plan without API calls.")
    args = parser.parse_args()
    if args.limit is None and args.reviews_per_book is None:
        args.reviews_per_book = 10
    if ((args.limit is not None and args.limit < 0)
            or (args.reviews_per_book is not None and args.reviews_per_book <= 0)
            or not math.isfinite(args.timeout) or args.timeout <= 0 or not args.model.strip()):
        parser.error("limit must be nonnegative, reviews-per-book and timeout positive, timeout finite, and model nonempty")

    # Import the existing implementations, keeping their prompts and definitions.
    from dotenv import load_dotenv
    from typesafe_sdk import RetryPolicy, TypeSafeAPIResponseValidationError, TypeSafeClient
    from jev_ai_scifi_tags import PROBABILITY_THRESHOLD, analyze_tags
    from sentiment import SENTIMENTS, analyze_sentiment
    from pacing import PACING, analyze_pacing

    tags_path = ROOT / "tags_scifi.json"
    tags = read_json(tags_path)
    validate_taxonomy(tags)
    reviews, audit, selection = load_reviews(args.data_dir, args.split, args.limit, args.seed, args.reviews_per_book)
    vocabularies = {"tags": [tag["id"] for tag in tags if tag["enabled"]],
                    "sentiment": SENTIMENTS, "pacing": list(PACING)}
    labels = load_labels(args.labels, set(vocabularies["tags"]), SENTIMENTS, PACING)
    if args.labels and not any(row["review_id"] in labels for row in reviews):
        raise ValueError("No supplied reference IDs match the selected sample.")
    collection_run = read_json(args.data_dir / "run.json")
    if collection_run.get("status") != "complete":
        raise ValueError("The review collection is not complete.")
    load_dotenv(ROOT / ".env")
    api_key = os.getenv("JEV_AI_KEY")
    if not args.dry_run and not api_key:
        raise ValueError("Set JEV_AI_KEY in your .env file first.")
    started_at = datetime.now(timezone.utc)
    output = args.output or ROOT / "data/jev_benchmarks" / (started_at.strftime("%Y%m%dT%H%M%S_%fZ") + ".json")
    output.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "schema_version": 1, "status": "dry_run" if args.dry_run else "running",
        "started_at": started_at.isoformat(), "finished_at": None,
        "provider": "Jev AI", "model_requested": args.model, "sdk_version": version("typesafe-sdk"),
        "evaluation_scope": "held_out_test" if args.split == "test" else "development_or_training_only",
        "quality_note": "Quality requires separate human labels; ratings are not reference labels.",
        "settings": {"split": args.split, "sample_seed": args.seed, "limit": args.limit,
                     "reviews_per_book": args.reviews_per_book,
                     "concurrency": 1, "sdk_max_retries": 0, "http_timeout_seconds": args.timeout,
                     "task_order": list(TASKS), "calls_per_review": 3,
                     "timing": "perf_counter; sequential, no warmup; review latency excludes checkpoint writes; p95 nearest rank"},
        "taxonomy": {"source": file_metadata(tags_path), "definitions": tags,
                     "thresholds": {tag["id"]: tag["threshold"] if tag.get("threshold") is not None else PROBABILITY_THRESHOLD
                                    for tag in tags if tag["enabled"]},
                     "selection_rule": "score > threshold (existing application behavior)",
                     "threshold_selection": "Existing application configuration; no benchmark tuning performed.",
                     "sentiment": SENTIMENTS, "pacing": PACING},
        "prompt_versions": {name: file_metadata(ROOT / name) for name in
                            ("jev_ai_scifi_tags.py", "sentiment.py", "sentiment_schema.py", "pacing.py")},
        "runner_version": file_metadata(Path(__file__)),
        "dataset": {"reviews": file_metadata(args.data_dir / "english_reviews.jsonl"),
                    "manifest": file_metadata(args.data_dir / "editions_manifest.csv"),
                    "collection_run": collection_run, "selection": selection},
        "references": file_metadata(args.labels) if args.labels else None,
        "selected_reviews": [{key: row[key] for key in ("review_id", "book_id", "work_id", "split")} for row in reviews],
        "input_audit": audit, "results": [], "summary": None,
    }
    # Exclusive creation prevents accidentally replacing a previous benchmark.
    with output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2, allow_nan=False)
    print(f"Selected {len(reviews)} {args.split} reviews; output: {output}", flush=True)
    for work_id, counts in selection["per_work"].items():
        if counts["included_split"]:
            print(f"  Work {work_id}: {counts['selected']} selected / {counts['eligible']} eligible", flush=True)
    if args.dry_run:
        return
    classifiers = {"tags": analyze_tags, "sentiment": analyze_sentiment, "pacing": analyze_pacing}
    started = time.perf_counter()
    try:
        with TypeSafeClient(api_key=api_key, model=args.model, timeout=args.timeout,
                            retry=RetryPolicy(max_retries=0)) as sdk_client:
            client = RecordingClient(sdk_client)
            for index, review in enumerate(reviews, 1):
                row = dict(review)
                row["reference"] = labels.get(row["review_id"])
                row["latency_seconds"] = None
                report["results"].append(row)
                review_started = time.perf_counter()
                try:
                    for task in TASKS:
                        row[task] = run_task(task, review["text"], client, tags, classifiers, args.model,
                                             (ValueError, TypeSafeAPIResponseValidationError))
                finally:
                    row["latency_seconds"] = time.perf_counter() - review_started
                    for task in TASKS:
                        if task not in row:
                            row[task] = {"status": "interrupted", "prediction": None, "latency_seconds": None}
                    save_report(output, report)
                print(f"[{index}/{len(reviews)}] {review['review_id']}: " +
                      ", ".join(f"{task}={row[task]['status']}" for task in TASKS), flush=True)
        report["status"] = "complete"
    except KeyboardInterrupt:
        report["status"] = "interrupted"
        raise
    except Exception as error:
        report.update(status="failed", error={"type": type(error).__name__, "message": str(error)})
        raise
    finally:
        report["finished_at"] = datetime.now(timezone.utc).isoformat()
        report["runtime_seconds"] = time.perf_counter() - started
        report["summary"] = summarize(report["results"], labels, vocabularies)
        save_report(output, report)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        raise SystemExit(str(error)) from error
