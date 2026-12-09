"""Launch with: python -m streamlit run review_app.py"""

import json

import pandas as pd
import streamlit as st

import review_evaluation as evaluation
from benchmark_jev_ai import TASKS
from sentiment_schema import is_scored_sentiment


def load_workspace(path):
    report, version = evaluation.read_report(path)
    st.session_state.workspace = {"path": str(path), "report": report, "version": version}
    return st.session_state.workspace


def accept_save(report, version, message):
    st.session_state.workspace.update(report=report, version=version)
    st.session_state.notice = message
    st.rerun()


def render_predictions(report, review):
    names = {tag["id"]: tag["name"] for tag in report["taxonomy"]["definitions"]}
    attempts = [("Original benchmark", review)]
    attempts.extend((f"{attempt['method']['label']} · {attempt['created_at']}", attempt)
                    for attempt in report.get("additional_evaluations", []) if attempt["review_id"] == review["review_id"])
    for label, attempt in attempts:
        with st.expander(label, expanded=len(attempts) == 1):
            for column, task in zip(st.columns(3), TASKS):
                with column:
                    output = evaluation.output_for(attempt, task)
                    st.markdown(f"**{task.title()}**")
                    st.caption(output.get("status", "not_recorded"))
                    if output.get("status") == "valid":
                        prediction = output["prediction"]
                        st.write(([names.get(tag, tag) for tag in prediction] or "No supported tags")
                                 if task == "tags" else prediction)
                    else:
                        st.write("No valid prediction")
                    if output.get("error"):
                        st.json(output["error"])
                    scores = output.get("raw_scores")
                    if scores:
                        if task == "sentiment" and is_scored_sentiment(report["taxonomy"]["sentiment"]):
                            st.caption(f"Mixed-sentiment probability: {scores['mixed']:.1%}")
                            scores = scores["score"]
                        frame = pd.DataFrame([{"label": names.get(key, key), "score": value} for key, value in scores.items()])
                        st.dataframe(frame.sort_values("score", ascending=False), hide_index=True)
                    latency = output.get("latency_seconds")
                    if latency is not None:
                        st.caption(f"{latency:.3f} seconds · {output.get('model_reported') or 'model version unreported'}")


def render_comparison(report):
    st.subheader("Compare methods")
    st.caption("Methods are scored on the same human-labeled reviews in this file. Repeated attempts use the first recorded result, including failures.")
    grouped = evaluation.methods(report)
    chosen = st.multiselect("Methods to compare", list(grouped), default=list(grouped),
                            format_func=lambda key: grouped[key]["method"]["label"],
                            key=f"methods_{st.session_state.workspace['version']}")
    comparison = evaluation.compare_methods(report, chosen)
    rows = []
    for task, result in comparison["tasks"].items():
        for item in result["methods"]:
            metrics = item["metrics"]
            rows.append({"task": task, "method": item["method"]["label"], "shared_labeled_reviews": result["sample_size"],
                         "valid_coverage": metrics["coverage"] if metrics else None,
                         "micro_F1": metrics["micro"]["f1"] if metrics else None,
                         "macro_F1": metrics["macro_f1"] if metrics else None,
                         "accuracy_or_exact_match": metrics.get("accuracy", metrics.get("exact_match_accuracy")) if metrics else None,
                         "sentiment_score_accuracy": metrics.get("score_accuracy") if metrics else None,
                         "mixed_flag_accuracy": metrics.get("mixed_accuracy") if metrics else None,
                         "mean_absolute_score_error": metrics.get("mean_absolute_error") if metrics else None})
    st.caption("For five-point sentiment, accuracy requires both score and mixed flag to match. F1 describes the five scores. Mean absolute score error uses valid outputs only; check coverage too.")
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    if not any(result["sample_size"] for result in comparison["tasks"].values()):
        st.info("Save human labels and collect predictions for the same reviews to calculate accuracy.")
    with st.expander("Per-label metrics and exact comparison review IDs"):
        st.json(comparison)
    st.caption(f"Split: {report['settings']['split']}. Train/dev scores are exploratory. Human labels can be influenced by predictions seen before labeling.")


def main():
    st.set_page_config(page_title="Review evaluation", page_icon="📖", layout="wide")
    st.title("Review evaluation")
    st.caption("Read a review. Label the book. Compare the methods.")
    available, issues = evaluation.report_inventory()
    if not available:
        st.info("Run benchmark_jev_ai.py first. No finished benchmark with review results was found in data/jev_benchmarks.")
        if issues:
            st.dataframe(pd.DataFrame(issues), hide_index=True)
        return
    open_report = st.session_state.pop("open_report", None)
    if open_report:
        st.session_state.report_choice = open_report["path"]
        st.session_state[f"current_review_{open_report['path']}"] = open_report["review_id"]
    with st.sidebar:
        st.header("Benchmark")
        entries = {str(item["path"]): item for item in available}
        path = st.selectbox("Results file", list(entries),
                            format_func=lambda key: f"{entries[key]['path'].name} · {entries[key]['split']} · {entries[key]['reviews']} reviews",
                            key="report_choice")
        st.caption("Labels and additional attempts are saved in this JSON file. Previous versions are backed up in .history.")
        reload_file = st.button("Reload file", help="Discard the open snapshot and load changes saved by another session.")
        if issues:
            with st.expander("Skipped files"):
                st.dataframe(pd.DataFrame(issues), hide_index=True)
    try:
        if reload_file or st.session_state.get("workspace", {}).get("path") != path:
            load_workspace(path)
        workspace = st.session_state.workspace
        report, version = workspace["report"], workspace["version"]
    except (OSError, ValueError, KeyError) as error:
        st.error(str(error))
        return
    if st.session_state.get("notice"):
        st.success(st.session_state.pop("notice"))
    completed = sum(all(task in (row.get("reference") or {}) for task in TASKS) for row in report["results"])
    first, second, third = st.columns(3)
    first.metric("Reviews", len(report["results"]))
    second.metric("Human-labeled", completed)
    third.metric("Methods", len(evaluation.methods(report)))
    review_tab, comparison_tab = st.tabs(["Review and label", "Method comparison"])
    with review_tab:
        with st.form("lookup"):
            requested_id = st.text_input("Review ID", placeholder="Paste the review_id from your benchmark",
                                         help="Searches the selected file first, then other finished benchmark files.")
            lookup = st.form_submit_button("Find review")
        current_key = f"current_review_{path}"
        if lookup:
            match = evaluation.find_review(report, requested_id)
            if match:
                st.session_state[current_key] = match["review_id"]
            else:
                for item in available:
                    if str(item["path"]) == path:
                        continue
                    other_report, _ = evaluation.read_report(item["path"])
                    other_review = evaluation.find_review(other_report, requested_id)
                    if other_review:
                        st.session_state.open_report = {"path": str(item["path"]), "review_id": other_review["review_id"]}
                        st.session_state.notice = f"Found this review in {item['path'].name}. Saves will go to that file."
                        st.rerun()
                st.warning("That ID is not in any finished benchmark file. Benchmark the review first, or choose another ID.")
                st.stop()
        review_ids = [row["review_id"] for row in report["results"]]
        chosen_id = st.session_state.get(current_key, review_ids[0])
        selected_id = st.selectbox("Or choose a benchmark review", review_ids,
                                  index=review_ids.index(chosen_id) if chosen_id in review_ids else 0,
                                  key=f"review_picker_{path}_{chosen_id}")
        review = evaluation.find_review(report, selected_id)
        prefix = f"{version}_{selected_id}"
        seen_key = f"predictions_seen_{path}_{selected_id}"
        reveal = st.checkbox("Show method predictions", key=f"reveal_{path}_{selected_id}",
                             help="Leave off while labeling to reduce influence from model predictions.")
        if reveal:
            st.session_state[seen_key] = True
        left, right = st.columns([1.15, 1])
        with left:
            st.subheader("Review text")
            st.caption(f"Work {review['work_id']} · Edition {review['book_id']} · {review['split']} split")
            st.text_area("Original review", review["text"], height=440, disabled=True, key=f"text_{prefix}")
            with st.expander("Label definitions"):
                st.caption("Application taxonomy captured in this benchmark; label only evidence about this book in the review.")
                st.dataframe(pd.DataFrame([{key: tag[key] for key in ("name", "description")}
                                          for tag in report["taxonomy"]["definitions"] if tag["enabled"]]), hide_index=True)
                st.json({task: report["taxonomy"][task] for task in ("sentiment", "pacing")})
        with right:
            st.subheader("Your reference labels")
            reference = review.get("reference") or {}
            names = {tag["id"]: tag["name"] for tag in report["taxonomy"]["definitions"] if tag["enabled"]}
            history = report.get("human_evaluations", {}).get(selected_id, [])
            last = history[-1] if history else {}
            scored_sentiment = is_scored_sentiment(report["taxonomy"]["sentiment"])
            if not scored_sentiment:
                st.info("This report uses legacy sentiment labels. Run a new benchmark to use scores from -2 to +2 and the independent mixed flag.")
            with st.form(f"reference_{prefix}"):
                reviewer = st.text_input("Your name or initials", value=st.session_state.get("reviewer_name", ""))
                tags = st.multiselect("Supported tags", list(names), default=reference.get("tags", []), format_func=names.get)
                tags_reviewed = st.checkbox("I have reviewed the tags (an empty selection means no supported tags)", value="tags" in reference)
                choices = {}
                if scored_sentiment:
                    saved_sentiment = reference.get("sentiment") or {}
                    score_options = [None, -2, -1, 0, 1, 2]
                    score_names = {None: "Not labeled yet", -2: "-2 Strongly negative", -1: "-1 Negative",
                                   0: "0 Neutral / balanced / indeterminate", 1: "+1 Positive", 2: "+2 Strongly positive"}
                    score = st.selectbox("Sentiment score", score_options,
                                         index=score_options.index(saved_sentiment.get("score")), format_func=score_names.get)
                    mixed_options = [None, False, True]
                    mixed = st.selectbox("Mixed sentiment", mixed_options,
                                         index=mixed_options.index(saved_sentiment.get("mixed")),
                                         format_func=lambda value: "Not labeled yet" if value is None else ("Yes" if value else "No"),
                                         help="Both substantive praise and criticism. This can be true at any score; zero alone does not mean mixed.")
                    choices["sentiment"] = {"score": score, "mixed": mixed}
                for task in (("pacing",) if scored_sentiment else ("sentiment", "pacing")):
                    options = ["Not labeled yet", *report["taxonomy"][task]]
                    choices[task] = st.selectbox(task.title(), options, index=options.index(reference[task]) if reference.get(task) in options else 0)
                notes = st.text_area("Evidence excerpts / notes", value=last.get("notes", ""),
                                     help="Record brief supporting excerpts or uncertainty for later adjudication.")
                submitted = st.form_submit_button("Save human labels", type="primary")
            if submitted:
                if not tags_reviewed:
                    st.error("Confirm that you reviewed the tags before saving.")
                else:
                    try:
                        updated, revision = evaluation.save_reference(path, version, selected_id,
                            {"tags": tags, **choices}, reviewer, notes, st.session_state.get(seen_key, False))
                        st.session_state.reviewer_name = reviewer.strip()
                        accept_save(updated, revision, "Human labels saved to the benchmark JSON.")
                    except (OSError, ValueError, KeyError) as error:
                        st.error(str(error))
            if last:
                st.caption(f"Last saved by {last['reviewer']} at {last['saved_at']}")
            with st.expander("Human label history"):
                st.json(history)
        if reveal:
            st.subheader("Saved predictions")
            render_predictions(report, review)
        st.divider()
        st.subheader("Run Jev on this review")
        st.caption("Runs the existing tag, sentiment, and pacing code with the report's taxonomy. Three API calls; results are saved as an additional attempt.")
        model = st.text_input("Exact Jev model ID", value=report["model_requested"], key=f"model_{path}")
        if st.button("Run Jev and save attempt", key="run_jev"):
            try:
                with st.spinner("Evaluating tags, sentiment, and pacing…"):
                    attempt = evaluation.run_jev(report, selected_id, model)
                    st.session_state.pending_attempt = {"path": path, "attempt": attempt}
                    updated, revision = evaluation.save_attempts(path, version, [attempt])
                    del st.session_state.pending_attempt
                    accept_save(updated, revision, "Jev attempt saved. Enable Show method predictions to inspect it.")
            except Exception as error:
                st.error(str(error))
        pending = st.session_state.get("pending_attempt")
        if pending and pending["path"] == path:
            st.warning("The API result is retained in this session but could not be saved. Reload the file, then save the retained attempt without another API call.")
            st.download_button("Download retained attempt", json.dumps(pending["attempt"], indent=2), "retained_attempt.json", "application/json")
            if st.button("Save retained attempt"):
                try:
                    updated, revision = evaluation.save_attempts(path, version, [pending["attempt"]])
                    del st.session_state.pending_attempt
                    accept_save(updated, revision, "Retained attempt saved.")
                except (OSError, ValueError) as error:
                    st.error(str(error))
    with comparison_tab:
        render_comparison(report)
        with st.expander("Add another method's benchmark results"):
            st.write("Upload a benchmark JSON using the same label definitions and review text. Matching review predictions are added to this file; human labels are kept from this file.")
            uploaded = st.file_uploader("Method benchmark JSON", type="json")
            if st.button("Import matching predictions", disabled=uploaded is None):
                try:
                    source = json.loads(uploaded.getvalue().decode("utf-8-sig"))
                    attempts = evaluation.import_attempts(report, source, uploaded.name)
                    updated, revision = evaluation.save_attempts(path, version, attempts)
                    accept_save(updated, revision, f"Processed {len(attempts)} matching review predictions; repeated imports are deduplicated.")
                except (OSError, ValueError, KeyError, TypeError) as error:
                    st.error(str(error))
        references = [{"review_id": row["review_id"], **row["reference"]} for row in report["results"] if row.get("reference")]
        st.download_button("Download human labels (JSONL)",
                           "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in references),
                           "human_labels.jsonl", "application/jsonl", disabled=not references)
        st.download_button("Download updated benchmark JSON", json.dumps(report, ensure_ascii=False, indent=2),
                           entries[path]["path"].name, "application/json")


if __name__ == "__main__":
    main()
