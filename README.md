# Recipe Remixer evals – LangChain Agent Evals 101 take-home

My solution to the [Agent Evals 101](https://github.com/langchain-samples/agent-evals-101-webinar) take-home (`recipe_remixer`), by Jessica Jyothi Priya.

Ran in Google Colab with Gemini (`gemini-3.5-flash-lite`, free tier) instead of OpenAI, swapping models via the `REMIXER_MODEL` / `JUDGE_MODEL` env vars.

## Files
| File | Exercise |
|---|---|
| `my_eval.py` | 3 & 5 – code evaluator `steps_match_ingredients` + experiment runner |
| `rewrite_eval.py` | 4 – single-step evaluator for `rewrite()` |
| `diet_judge.py` | 6 – naive vs aligned LLM judges on 10 human-labeled recipes |
| `heldout_judge.py` | 6 – the same judges on 6 held-out recipes |
| `v2_judge.py` | 6 – aligned judge v2, tested on a fresh held-out set |

To run: copy these files into `recipe_remixer/` in the webinar repo, then e.g. `python -m recipe_remixer.my_eval`.

## Results

**1. Found the bug.** Steps still said "slice the chicken" after a vegetarian remix. In the trace, the agent's output had the right ingredients (tofu), but the `rewrite` step's input still had chicken breast: `remix()` called `rewrite(original)` instead of `rewrite(draft)`.

**2. Built a dataset.** Uploaded the 20 saved traces plus my own run → `recipe-remixer-dataset` (21 examples).

**3. Code evaluator (`steps_match_ingredients`).** Finds ingredients that were swapped out and checks the steps no longer mention them, ignoring descriptor words like "breast" and words the new ingredient shares ("stock" in vegetable stock). Buggy agent: **0.13** avg.

**4. Single-step evaluator.** Gave `rewrite()` a correctly swapped recipe built from the app's own `SUBSTITUTES` table, skipping the agent. Score: **1.00 (21/21)**. So `rewrite` works; the bug is in what the agent passes to it.

**5. Fix and compare.** Changed `rewrite(original)` → `rewrite(draft)`. Score: **0.13 → 1.00**, with 13 recipes going from fail to pass.

**6. My own judge: "Does the remixed recipe actually fit the requested diet?"** The steps check can't catch this; it tests the app's core promise. I labeled 10 recipes, including hidden violations (fish sauce, Worcestershire, traditional parmesan, ghee) and false-alarm traps (eggs aren't dairy, shrimp is fine for dairy free, egg noodles are vegetarian).

| Judge | Labeled (10) | Held-out v1 (6) | Fresh held-out (6) |
|---|---|---|---|
| Naive (question only) | 7/10 | 5/6 | 6/6 |
| Aligned v1 (explicit diet definitions) | 10/10 | 5/6 | 6/6 |
| Aligned v2 (+ "judge the source, not the label") | 10/10 | 6/6* | 6/6 |

\* Held-out v1 was used to design v2, so this score is not independent.

**What happened, step by step**
- **Labeled set:** the naive judge missed parmesan and Worcestershire and wrongly failed egg noodles; aligned v1 got all 10.
- **Held-out v1** (ingredients the prompt never names: lard, shrimp paste, milk chocolate, lactose-free milk, paneer, egg custard): aligned v1's advantage disappeared. Both judges scored 5/6, and both passed a "dairy-free" smoothie made with lactose-free milk, which is still cow's milk. Part of v1's 10/10 came from definitions written for the test.
- **v2** adds a general rule rather than a one-ingredient patch: judge what an ingredient is made from, not its label or marketing name, and don't fail an ingredient just because its name sounds forbidden. It fixes the lactose-free miss with no regression on the labeled set.
- **Fresh held-out** (A2 milk, skyr, cocoa butter, bonito dashi, oyster sauce, agar): all three judges scored 6/6. This confirms v2 didn't break anything, but the set was too easy to separate the judges. The model already knows these ingredients.

**Takeaways**
- Narrow questions with explicit definitions help, but a score on examples the prompt was written for overstates real performance. Keep a held-out set, and refresh it once it has been used to make design decisions.
- The hard cases weren't unfamiliar ingredients but misleading labels ("lactose-free"). The next held-out set should focus on those: "non-dairy" creamers containing milk protein, "plant-based" products containing milk, and so on.
- A judge needs both kinds of test case: violations it should catch and look-alikes it shouldn't flag (cocoa butter, agar, eggs).

**Note:** some runs in the full-agent experiments hit Gemini free-tier rate limits (shown as errors in LangSmith); averages cover the runs that completed.
