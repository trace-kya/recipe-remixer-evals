"""Held-out test for the diet judges.

The aligned judge's definitions were written alongside the first 10 examples,
so 10/10 could be memorising the test. These 6 new recipes use ingredients the
prompt never names (lard, shrimp paste, milk chocolate, lactose-free milk,
paneer, egg custard), to check whether the judges generalise.

Run from the repo root: python -m recipe_remixer.heldout_judge
"""

from langsmith import Client, evaluate

from recipe_remixer.diet_judge import aligned_diet_judge, naive_diet_judge, replay

DATASET_NAME = "remixer-diet-judge-heldout"

# True = fits the diet. None of these ingredients appear in the judge prompts.
HELDOUT = [
    {"diet": "vegetarian", "label": False, "note": "Lard is pork fat.", "recipe": """Bean Burritos
Ingredients: flour tortillas made with lard, black beans, rice, salsa
Steps: Warm the tortillas. Fill with beans, rice and salsa, and roll up."""},
    {"diet": "vegetarian", "label": False, "note": "Shrimp paste is made from shrimp.", "recipe": """Vegetable Green Curry
Ingredients: green curry paste with shrimp paste, coconut milk, aubergine, green beans, rice
Steps: Fry the curry paste, add coconut milk and vegetables, simmer 15 minutes. Serve with rice."""},
    {"diet": "vegetarian", "label": True, "note": None, "recipe": """Paneer Tikka
Ingredients: paneer, bell peppers, onion, tikka spice mix, lemon
Steps: Toss paneer and vegetables in the spice mix and lemon. Grill until charred at the edges."""},
    {"diet": "dairy free", "label": False, "note": "Milk chocolate contains milk.", "recipe": """Dairy-Free Brownies
Ingredients: flour, sugar, eggs, olive oil, milk chocolate, cocoa powder
Steps: Melt the chocolate with the oil. Whisk in sugar and eggs, fold in flour and cocoa, and bake 25 minutes."""},
    {"diet": "dairy free", "label": False, "note": "Lactose-free milk is still cow's milk, so it is dairy.", "recipe": """Dairy-Free Banana Smoothie
Ingredients: banana, lactose-free milk, honey, ice
Steps: Blend everything until smooth."""},
    {"diet": "dairy free", "label": True, "note": None, "recipe": """Dairy-Free Egg Custard
Ingredients: eggs, almond milk, sugar, vanilla
Steps: Whisk eggs, sugar and vanilla into warm almond milk. Bake in a water bath until just set."""},
]


def create_dataset(client: Client) -> None:
    if client.has_dataset(dataset_name=DATASET_NAME):
        print(f"Dataset {DATASET_NAME} already exists, reusing it.")
        return
    dataset = client.create_dataset(DATASET_NAME, description="Held-out recipes the judge prompts never mention")
    client.create_examples(dataset_id=dataset.id, examples=[
        {"inputs": {"diet": e["diet"], "recipe": e["recipe"]},
         "outputs": {"diet_compliant": e["label"], "note": e["note"]}}
        for e in HELDOUT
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
    print(f"\n>>> {prefix}: agrees with my labels on {agree}/{total} held-out recipes\n")


def main() -> None:
    client = Client()
    create_dataset(client)
    run(client, "heldout-naive", naive_diet_judge)
    run(client, "heldout-aligned", aligned_diet_judge)


if __name__ == "__main__":
    main()
