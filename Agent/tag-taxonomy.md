# Starter taxonomy v0.1

Assign a tag when the review provides evidence that the concept applies to the book and meets the inclusion rule. Treat these as pilot labels. Revise definitions using development reviews and freeze the version before evaluating held-out reviews.

| Tag | Inclusion rule | Exclude |
|---|---|---|
| first_contact | An initial encounter with extraterrestrial intelligence for a civilization | Routine interactions with known alien civilizations |
| alien_civilization | An extraterrestrial society, culture, or civilization plays a role | Unexplained creatures or an unidentified signal alone |
| artificial_intelligence | Machine intelligence makes decisions or meaningfully shapes events | Ordinary automation and electronics |
| time_travel | People, objects, or information travel between times in the story | Flashbacks and nonlinear narration |
| space_colonization | Establishing or maintaining an off-Earth settlement matters to the story | Space travel or a brief visit to another world |
| interstellar_travel | Travel between star systems features in the story | Travel confined to one planetary system |
| dystopian_society | Systemic oppression or dehumanizing control defines the society | A grim setting without evidence of systemic control |
| post_apocalyptic | Events take place in the aftermath of a civilization-scale collapse | An impending disaster or isolated destruction |
| genetic_engineering | Deliberate modification of living organisms' genes features in the story | Natural evolution or unexplained mutations |
| virtual_reality | Characters experience or interact with a simulated environment that matters to the story | Ordinary screen use or abstract computer modeling |

## Pacing

Use `slow`, `moderate`, `fast`, `varies`, or `unmentioned`. Apply these to narrative pace as described by the reviewer. Use `varies` when the review describes materially different pacing across sections. Treat book length alone as insufficient evidence.

## Sentiment (ordinal-mixed-v1)

Return `{"score": 1, "mixed": true}`: an integer score and a separate boolean flag.
Judge the reviewer's opinion of this book, not the mood of the story or other books.

| Score | Meaning |
|---|---|
| -2 | Strongly negative: emphatic, strongly unfavorable overall opinion |
| -1 | Negative: unfavorable overall opinion without strong negative intensity |
| 0 | No net positive or negative stance: neutral/descriptive, indeterminate, or balanced praise and criticism |
| +1 | Positive: favorable overall opinion without strong positive intensity |
| +2 | Strongly positive: emphatic, strongly favorable overall opinion |

Set `mixed` to `true` when the reviewer expresses both substantive praise and
substantive criticism, even when one dominates the overall verdict. Otherwise
set it to `false`. A zero score alone does not imply mixed sentiment. Mixed
sentiment can occur at any score; do not infer it from star ratings or uncertainty.
For example, balanced praise and criticism can be `{"score": 0, "mixed": true}`,
while descriptive text can be `{"score": 0, "mixed": false}`.

`sentiment_schema.py` records these definitions and the inference rules. The
classifier selects the most probable score (ties prefer closest to zero, then
the lower signed score) and flags mixed sentiment only when its independent
probability is strictly greater than 0.5. Historical categorical reports retain
their original definitions and require fresh inference and human annotation to
use this scale; do not automatically convert their labels.
