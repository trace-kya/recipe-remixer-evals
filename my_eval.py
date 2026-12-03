"""My evaluator for Recipe Remixer.

Code check: every ingredient the agent swapped OUT should be gone from the steps.
If the recipe swapped chicken breast for tofu, no step should still mention chicken.

Run from the repo root: python -m recipe_remixer.my_eval
"""

import os
import re
import time

from langsmith import evaluate

from recipe_remixer.agent import remix

PAUSE_SECONDS = 25  # each recipe makes ~4 model calls; Gemini free tier allows 15 per minute

# Words that describe an ingredient but don't identify it on their own.
GENERIC_WORDS = {"ground", "fresh", "dried", "large", "small", "breast", "breasts",
                 "thighs", "heavy", "whole", "sliced", "chopped"}


def swapped_out_words(original: list[str], new: list[str]) -> set[str]:
    """Key words of ingredients that were removed and don't appear in any new ingredient."""
    removed = [name for name in original if name not in new]
    new_words = {w for name in new for w in name.split()}
    return {w for name in removed for w in name.split()
            if w not in GENERIC_WORDS and w not in new_words}


def steps_match_ingredients(inputs: dict, outputs: dict) -> dict:
    if not outputs or "ingredients" not in outputs:  # the run itself failed (e.g. rate limit)
        return {"key": "steps_match_ingredients", "score": None, "comment": "Run failed, nothing to check."}
    original = [i["name"].lower() for i in inputs["recipe"]["ingredients"]]
    new = [name.lower() for name in outputs["ingredients"]]
    steps = " ".join(outputs["steps"]).lower()
    leftovers = sorted(w for w in swapped_out_words(original, new)
                       if re.search(rf"\b{re.escape(w)}s?\b", steps))
    return {
        "key": "steps_match_ingredients",
        "score": int(not leftovers),
        "comment": f"Steps still mention: {leftovers}" if leftovers else "Steps match the new ingredients.",
    }


def target(inputs: dict) -> dict:
    time.sleep(PAUSE_SECONDS)
    return remix(inputs["message"], inputs["recipe"])


def main() -> None:
    evaluate(
        target,
        data=os.environ["REMIXER_DATASET_NAME"],
        evaluators=[steps_match_ingredients],
        experiment_prefix=os.environ.get("EXPERIMENT_PREFIX", "remixer-buggy"),
        max_concurrency=1,
    )


if __name__ == "__main__":
    main()
