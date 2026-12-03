"""Single-step evaluator: test `rewrite` on its own, without running the agent.

For each dataset recipe, build the CORRECT new recipe directly (swap ingredients
using the app's own SUBSTITUTES table, keep the original steps), hand it to
`rewrite`, and check the rewritten steps with the same evaluator as before.

If this passes while the full agent fails, `rewrite` itself works fine and the
bug is in what the agent passes to it.

Run from the repo root: python -m recipe_remixer.rewrite_eval
"""

import os
import time

from langsmith import evaluate

from recipe_remixer.agent import SUBSTITUTES, Ingredient, Recipe, rewrite
from recipe_remixer.my_eval import steps_match_ingredients

PAUSE_SECONDS = 6  # one model call per recipe, so a short pause is enough


def target(inputs: dict) -> dict:
    time.sleep(PAUSE_SECONDS)
    diet = inputs["message"].lower().replace("make this", "").strip()
    swaps = SUBSTITUTES.get(diet, {})
    recipe = inputs["recipe"]
    new_ingredients = [
        Ingredient(name=swaps.get(i["name"].lower(), i["name"]), quantity=i["quantity"])
        for i in recipe["ingredients"]
    ]
    correct_draft = Recipe(dish=recipe["dish"], ingredients=new_ingredients, steps=recipe["steps"])
    steps = rewrite(correct_draft)
    return {"ingredients": [i.name for i in new_ingredients], "steps": steps}


def main() -> None:
    evaluate(
        target,
        data=os.environ["REMIXER_DATASET_NAME"],
        evaluators=[steps_match_ingredients],
        experiment_prefix="rewrite-only",
        max_concurrency=1,
    )


if __name__ == "__main__":
    main()
