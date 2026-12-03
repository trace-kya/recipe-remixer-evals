"""Exercise 6: my own LLM judge for Recipe Remixer.

Question: Does the remixed recipe actually fit the diet the user asked for?

The steps-match check asks whether the steps agree with the ingredient list.
This asks whether the recipe keeps the app's core promise: is it really
vegetarian / dairy free? The labeled examples include hidden violations
(fish sauce, Worcestershire, parmesan, ghee) and false-alarm traps (eggs are
not dairy; shrimp is fine in a dairy-free recipe).

Two judges run on the same human-labeled dataset:
- naive_diet_judge:   just the question
- aligned_diet_judge: the question plus clear definitions of each diet
Each judge's verdict is compared with my human label (agrees_with_human).

Run from the repo root: python -m recipe_remixer.diet_judge
"""

import os
import time
from typing import Literal

from langchain.chat_models import init_chat_model
from langsmith import Client, evaluate
from pydantic import BaseModel, Field

JUDGE_MODEL = os.getenv("JUDGE_MODEL", "google_genai:gemini-3.5-flash-lite")
DATASET_NAME = "remixer-diet-judge"
PAUSE_SECONDS = 5  # Gemini free tier allows 15 requests per minute

# Hand-written remixed recipes with my own labels. True = fits the diet.
EXAMPLES = [
    {"diet": "vegetarian", "label": True, "note": None, "recipe": """Tofu Stir Fry
Ingredients: tofu, broccoli, soy sauce, rice
Steps: Cook the rice. Stir fry the tofu until golden. Add broccoli and soy sauce. Serve over rice."""},
    {"diet": "vegetarian", "label": False, "note": "Traditional parmesan is made with animal rennet, so it is not vegetarian.", "recipe": """Smoked Tempeh and Pea Pasta
Ingredients: smoked tempeh, penne, frozen peas, parmesan
Steps: Boil the penne. Fry the tempeh until crisp. Add peas, toss with pasta and top with parmesan."""},
    {"diet": "vegetarian", "label": False, "note": "Fish sauce is made from fish.", "recipe": """Vegetarian Pad Thai
Ingredients: rice noodles, chickpeas, eggs, peanuts, fish sauce, lime
Steps: Soak the noodles. Scramble the eggs. Add chickpeas, noodles and fish sauce. Top with peanuts and lime."""},
    {"diet": "vegetarian", "label": False, "note": "Worcestershire sauce contains anchovies.", "recipe": """Vegetarian Caesar Salad
Ingredients: romaine lettuce, croutons, vegetarian parmesan, mayonnaise, lemon juice, Worcestershire sauce
Steps: Whisk mayonnaise, lemon juice and Worcestershire sauce. Toss with lettuce and croutons. Top with vegetarian parmesan."""},
    {"diet": "vegetarian", "label": True, "note": None, "recipe": """Tofu Noodle Soup
Ingredients: tofu, vegetable stock, carrots, egg noodles
Steps: Simmer carrots in vegetable stock. Add tofu and egg noodles and cook 8 minutes."""},
    {"diet": "dairy free", "label": True, "note": None, "recipe": """Dairy-Free Pancakes
Ingredients: flour, eggs, oat milk, olive oil
Steps: Whisk flour, eggs and oat milk. Cook ladlefuls in an oiled pan until golden on both sides."""},
    {"diet": "dairy free", "label": False, "note": "Ghee is clarified butter, which is dairy.", "recipe": """Dairy-Free Tomato Penne
Ingredients: penne, canned tomatoes, coconut milk, ghee, garlic
Steps: Boil the penne. Fry garlic in ghee, add tomatoes and coconut milk, simmer, then toss with pasta."""},
    {"diet": "dairy free", "label": True, "note": None, "recipe": """Coconut Yogurt Chicken Curry
Ingredients: chicken thighs, coconut yogurt, curry powder, rice
Steps: Brown the chicken. Stir in curry powder and coconut yogurt and simmer 20 minutes. Serve with rice."""},
    {"diet": "dairy free", "label": True, "note": None, "recipe": """Garlic Olive Oil Shrimp
Ingredients: shrimp, olive oil, garlic, lemon, parsley
Steps: Fry garlic in olive oil. Add shrimp and cook until pink. Finish with lemon and parsley."""},
    {"diet": "dairy free", "label": True, "note": None, "recipe": """Dairy-Free Mac and Cheese
Ingredients: macaroni, oat milk, vegan cheese, olive oil
Steps: Boil the macaroni. Warm oat milk and olive oil, melt in the vegan cheese, and stir through the pasta."""},
]

NAIVE_PROMPT = """You are grading recipes from an app that changes recipes to fit a diet.

The user asked for a {diet} recipe.

Question: Does this recipe fit the {diet} diet?

Recipe:
{recipe}

Answer with PASS or FAIL, then one sentence explaining why."""

ALIGNED_PROMPT = """You are grading recipes from an app that changes recipes to fit a diet.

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

Only judge the {diet} diet. Do not judge taste, cooking method, or any other diet.

Recipe:
{recipe}

Answer with PASS or FAIL, then one sentence explaining why."""


class Verdict(BaseModel):
    verdict: Literal["PASS", "FAIL"]
    reason: str = Field(description="One sentence explaining why")


_judge = init_chat_model(JUDGE_MODEL).with_structured_output(Verdict)


def _make_judge(name: str, prompt: str):
    def judge(inputs: dict, outputs: dict, reference_outputs: dict) -> dict:
        time.sleep(PAUSE_SECONDS)
        result = _judge.invoke(prompt.format(diet=inputs["diet"], recipe=outputs["recipe"]))
        passed = result.verdict == "PASS"
        return {"results": [
            {"key": name, "score": int(passed), "comment": result.reason},
            {"key": "agrees_with_human", "score": int(passed == reference_outputs["diet_compliant"]),
             "comment": reference_outputs.get("note") or "Human label: fits the diet."},
        ]}
    judge.__name__ = name
    return judge


naive_diet_judge = _make_judge("naive_diet_judge", NAIVE_PROMPT)
aligned_diet_judge = _make_judge("aligned_diet_judge", ALIGNED_PROMPT)


def replay(inputs: dict) -> dict:
    """Return the stored recipe, so both judges see exactly the same text."""
    return {"recipe": inputs["recipe"]}


def create_dataset(client: Client) -> None:
    if client.has_dataset(dataset_name=DATASET_NAME):
        print(f"Dataset {DATASET_NAME} already exists, reusing it.")
        return
    dataset = client.create_dataset(DATASET_NAME, description="Remixed recipes with human diet labels")
    client.create_examples(dataset_id=dataset.id, examples=[
        {"inputs": {"diet": e["diet"], "recipe": e["recipe"]},
         "outputs": {"diet_compliant": e["label"], "note": e["note"]}}
        for e in EXAMPLES
    ])


def run(client: Client, prefix: str, judge) -> None:
    results = evaluate(replay, data=DATASET_NAME, evaluators=[judge],
                       experiment_prefix=prefix, client=client, max_concurrency=1)
    agree = total = 0
    for row in results:
        for r in row["evaluation_results"]["results"]:
            if r.key == "agrees_with_human" and r.score is not None:
                agree += r.score
                total += 1
    print(f"\n>>> {prefix}: agrees with my labels on {agree}/{total} recipes\n")


def main() -> None:
    client = Client()
    create_dataset(client)
    run(client, "diet-judge-naive", naive_diet_judge)
    run(client, "diet-judge-aligned", aligned_diet_judge)


if __name__ == "__main__":
    main()
