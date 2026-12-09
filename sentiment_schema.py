"""Versioned sentiment definitions shared by inference, reports, and human labeling."""

SENTIMENTS = {
    "version": "ordinal-mixed-v1",
    "scores": {
        "-2": "Strongly negative: an emphatic, strongly unfavorable overall opinion of the book.",
        "-1": "Negative: an unfavorable overall opinion, without strong negative intensity.",
        "0": "No net positive or negative stance: neutral/descriptive, indeterminate, or balanced praise and criticism. This score alone does not imply mixed sentiment.",
        "1": "Positive: a favorable overall opinion, without strong positive intensity.",
        "2": "Strongly positive: an emphatic, strongly favorable overall opinion of the book.",
    },
    "mixed": {
        "true": "The reviewer expresses both substantive praise and substantive criticism of this book, even if one dominates the overall verdict.",
        "false": "The review does not express both substantive praise and substantive criticism of this book. Neutrality or uncertainty alone is not mixed sentiment.",
    },
    "mixed_threshold": 0.5,
    "mixed_selection_rule": "Probability strictly greater than mixed_threshold.",
    "score_selection_rule": "Highest probability; ties prefer closest to zero, then the lower signed score.",
}


def is_scored_sentiment(definitions):
    return isinstance(definitions, dict) and definitions.get("version") == SENTIMENTS["version"]


def validate_sentiment(value, definitions):
    """Validate the saved version without guessing a conversion from legacy labels."""
    if is_scored_sentiment(definitions):
        if (not isinstance(value, dict) or set(value) != {"score", "mixed"}
                or type(value["score"]) is not int or value["score"] not in range(-2, 3)
                or type(value["mixed"]) is not bool):
            raise ValueError("Sentiment needs an integer score from -2 to +2 and an explicit boolean mixed flag.")
    elif not isinstance(value, str) or value not in definitions:
        raise ValueError("Select a valid sentiment from this report's saved definitions.")
