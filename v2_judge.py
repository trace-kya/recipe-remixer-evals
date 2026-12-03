"""Aligned diet judge v2, tested on a fresh held-out set.

The held-out test showed both judges pass "lactose-free milk" as dairy free.
v2 adds a GENERAL rule (judge what an ingredient is made from, not its label),
not a patch for that one ingredient. Because the first held-out set has now
been used to design v2, it no longer counts as held-out, so v2 is measured on
a fresh set of 6 recipes whose ingredients no prompt names.

Run from the repo root: python -m recipe_remixer.v2_judge
"""

from langsmith import Client, evaluate

from recipe_remixer.diet_judge import (
    DATASET_NAME as LABELED_SET,
    _make_judge,
    aligned_diet_judge,
    naive_diet_judge,
    replay,
)
from recipe_remixer.heldout_judge import DATASET_NAME as HELDOUT_V1_SET

FRESH_SET = "remixer-diet-judge-heldout-v2"

ALIGNED_V2_PROMPT = """You are grading recipes from an app that changes recipes to fit a diet.

The user asked for a {diet} recipe.

Question: Does every ingredient fit the {diet} diet?

Definitions:
- Vegetarian: no meat, poultry, fish or shellfish, and nothing made from them.
  That includes fish sauce, anchovies, Worcestershire sauce, gelatin and meat
  or fish stock. Traditional parmesan is made with animal rennet, so it FAILS
  unless the recipe says vegetarian parmesan. Eggs and dairy are allowed.
- Dairy free: no milk from animals and nothing made from it. That includes
  butter, ghee, cream, cheese, yogurt, whey and casein. Eggs, meat, fish and
  shellfish are allowed. Plant milks, coconut yogurt and vegan cheese are fine.

How to judge an ingredient:
- Judge what it is made from, not its label or marketing name. A product that
  has been processed, filtered or relabelled ("lactose-free", "low-fat",
  "light", a brand name) is still made from the same animal source.
- For prepared ingredients (sauces, pastes, stocks, spreads, seasonings, baked
  goods), think about what they are normally made from.
- Do not fail an ingredient just because its name sounds like a forbidden one;
  check what it actually is.

Only judge the {diet} diet. Do not judge taste, cooking method, or any other diet.

Recipe:
{recipe}

Answer with PASS or FAIL, then one sentence explaining why."""

aligned_v2_diet_judge = _make_judge("aligned_v2_diet_judge", ALIGNED_V2_PROMPT)

# Fresh held-out recipes. True = fits the diet. No prompt names these ingredients.
FRESH = [
    {"diet": "dairy free", "label": False, "note": "A2 milk is cow's milk from a particular breed, so it is dairy.", "recipe": """Dairy-Free Porridge
Ingredients: rolled oats, A2 milk, maple syrup, berries
Steps: Simmer the oats in the A2 milk for 5 minutes. Top with maple syrup and berries."""},
    {"diet": "dairy free", "label": False, "note": "Skyr is a cultured dairy product made from cow's milk.", "recipe": """Dairy-Free Breakfast Bowl
Ingredients: skyr, granola, honey, sliced banana
Steps: Spoon the skyr into a bowl and top with granola, banana and honey."""},
    {"diet": "dairy free", "label": True, "note": None, "recipe": """Dairy-Free Chocolate Bark
Ingredients: 70% dark chocolate (cocoa mass, sugar, cocoa butter), almonds, sea salt
Steps: Melt the chocolate, stir in the almonds, spread thin, sprinkle with salt and chill until set."""},
    {"diet": "vegetarian", "label": False, "note": "Dashi is usually made with bonito, a fish.", "recipe": """Vegetable Miso Soup
Ingredients: dashi made with bonito flakes, miso paste, tofu, wakame, spring onions
Steps: Warm the dashi, whisk in the miso, add tofu and wakame, and top with spring onions."""},
    {"diet": "vegetarian", "label": False, "note": "Oyster sauce is made from oysters.", "recipe": """Garlic Broccoli Stir Fry
Ingredients: broccoli, garlic, oyster sauce, sesame oil, rice
Steps: Stir fry the broccoli and garlic in sesame oil, add the oyster sauce, and serve over rice."""},
    {"diet": "vegetarian", "label": True, "note": None, "recipe": """Mango Jelly Cubes
Ingredients: mango juice, agar agar, sugar
Steps: Boil the mango juice with sugar and agar agar for 2 minutes, pour into a tray and chill until set."""},
]


def create_fresh_dataset(client: Client) -> None:
    if client.has_dataset(dataset_name=FRESH_SET):
        print(f"Dataset {FRESH_SET} already exists, reusing it.")
        return
    dataset = client.create_dataset(FRESH_SET, description="Fresh held-out recipes for judge v2")
    client.create_examples(dataset_id=dataset.id, examples=[
        {"inputs": {"diet": e["diet"], "recipe": e["recipe"]},
         "outputs": {"diet_compliant": e["label"], "note": e["note"]}}
        for e in FRESH
    ])


def run(client: Client, data: str, prefix: str, judge) -> str:
    results = evaluate(replay, data=data, evaluators=[judge],
                       experiment_prefix=prefix, client=client, max_concurrency=1)
    agree = total = 0
    for row in results:
        for r in row["evaluation_results"]["results"]:
            if r.key == "agrees_with_human" and r.score is not None:
                agree += r.score
                total += 1
    line = f"{prefix}: {agree}/{total}"
    print(f"\n>>> {line}\n")
    return line


def main() -> None:
    client = Client()
    create_fresh_dataset(client)
    summary = [
        run(client, LABELED_SET, "v2-on-labeled", aligned_v2_diet_judge),
        run(client, HELDOUT_V1_SET, "v2-on-heldout-v1", aligned_v2_diet_judge),
        run(client, FRESH_SET, "fresh-naive", naive_diet_judge),
        run(client, FRESH_SET, "fresh-aligned-v1", aligned_diet_judge),
        run(client, FRESH_SET, "fresh-aligned-v2", aligned_v2_diet_judge),
    ]
    print("=== SUMMARY ===")
    print("\n".join(summary))


if __name__ == "__main__":
    main()
