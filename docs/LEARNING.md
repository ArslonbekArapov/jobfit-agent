# Learning guide: how JobFit Agent works

This guide explains the project in simple English so you can explain every part in an interview. Read it with the code open.

## 1. The big idea in one paragraph

A recruiter compares two documents: a job posting and a CV. We do the same in four steps. **Parse** both texts into structured data (skills, years, bullet points). **Score** how well they match with numbers you can explain. **Decide** what to produce next (a cover letter, or a learning plan if the match is weak). **Generate** text and **verify** it does not invent anything. An "agent" is just a program where some of these decisions are made by a planner (rules or an LLM) that calls tools and looks at the results.

## 2. Each file, and why it exists

### `skills.py`: turning text into skills

- `SKILL_TAXONOMY` maps a canonical name to a category and aliases: `"scikit-learn": ("ml_framework", ["scikit-learn", "sklearn", ...])`. This is called **normalisation**: different spellings become one key, so we can compare sets.
- `extract_skills()` builds one regular expression per skill. We cannot use `\b` (word boundary) because `C++` ends with `+`, which is not a word character. So we use **look-arounds**: `(?<![a-z0-9])` means "not preceded by a letter or digit".
- Some aliases are normal English words ("rest", "spring", "go"). We only accept them with their usual capital letters (`REST`, `Spring`). This is a cheap way to cut false positives.
- `IMPLIES`: if you used FastAPI, you have built a REST API. `RELATED_GROUPS`: PyTorch and TensorFlow are close substitutes, used for partial credit.

**Interview tip:** say why you chose rules over a neural model: free, fast (about 2 ms per pair), deterministic, testable. Then say the weakness: unknown skills are missed. That shows judgement.

### `parsing.py`: finding structure

- Job postings have sections. We walk line by line and remember the current section from headings ("Requirements", "Nice to have", "Benefits"). Skills in "Benefits" are ignored. Skills in "Nice to have", or in a line with "is a plus", become preferred.
- Years required: a regex finds "3+ years ... experience". We take the **largest** number, because "3+ years Python, 1 year Docker" means the bar is 3.
- Years in a CV: we find date ranges like `Mar 2025 - Aug 2025` or `2021 - Present`, then **merge overlapping intervals** (the classic interval-merge algorithm: sort by start, extend the current interval while the next one overlaps). Education dates are cut off so a degree does not count as work.
- `InputError` is raised for empty or huge input. Validating at the edge keeps the rest of the code simple.

### `scoring.py`: an explainable score

```
score = 0.50 * required_coverage      # share of required skills you have (related skill = half)
      + 0.15 * preferred_coverage
      + 0.20 * text_similarity        # TF-IDF cosine, rescaled
      + 0.15 * experience_match       # your years / required years, max 1
```

- **TF-IDF** (term frequency - inverse document frequency) turns a text into a vector where each word gets a weight: frequent in this document = higher, common everywhere = lower. **Cosine similarity** is the cosine of the angle between two vectors: 1 = same direction, 0 = nothing in common. We use `sublinear_tf` (log of counts) so repeating a word 20 times does not dominate, and 1-2 word n-grams so "machine learning" counts as a phrase.
- Raw cosine between a CV and a posting rarely goes above 0.4, so we divide by 0.4 and cap at 1.
- The score is a **weighted sum**, not a black box. Each component is returned, so the UI can show bars and the gap list can explain what to fix.

### `generation.py`: writing without lying

- `rank_bullets()` scores each existing CV bullet by `0.6 * TF-IDF similarity + 0.4 * job skills it shows`. It only **selects**; it never rewrites. This makes the offline mode safe by design.
- `template_cover_letter()` fills a template with facts from the CV and openly names one or two gaps.
- `grounding_check()` splits text into sentences, extracts skills from each, and reports skills that the CV does not contain. Sentences that admit a gap ("I have not yet used X") are skipped. This is a simple **hallucination detector**, and it runs on LLM output too.

### `agent.py`: what makes it an agent

- **Tools** are plain Python functions with a name, a description and a JSON schema for their input. The same tools serve both "brains".
- `AgentState` holds the documents and the results so far. Tools read and write it, so the LLM never has to copy long texts into tool arguments.
- `run_tool()` never raises. Errors go back to the planner as `{"error": ...}` with `is_error=True`, so an LLM can correct itself instead of crashing the program.
- **OfflineAgent:** a fixed plan with one real decision: if the fit is weak, skip the cover letter and return a learning plan.
- **ClaudeAgent:** the standard tool-use loop:
  1. Send the conversation and the tool list to the model.
  2. If the reply contains `tool_use` blocks, run each tool and send **all** results back in **one** user message, each with the matching `tool_use_id`.
  3. Repeat until the model calls `submit_report`.
  4. Safety rails: a step limit (12), checks for `refusal` and `max_tokens` stop reasons, and a fallback to the offline agent if anything fails.
- Why give the model a `submit_report` tool instead of reading its final text? Because a tool has a schema, so we get structured JSON (summary, bullets, letter) instead of parsing free text.

### `api.py` and `cli.py`

- FastAPI checks input with **Pydantic** models (`min_length`, `max_length`, `Literal` for the mode) and returns `422` automatically when input is wrong. Our own `InputError` becomes `422`, configuration problems become `400`, and anything unexpected becomes `500` without leaking a stack trace.
- The CLI uses `argparse` and returns exit code `2` on bad input, which is the Unix convention.

## 3. Why each technology

| Tool | Why here |
|---|---|
| Python | The standard language for AI engineering |
| scikit-learn | TF-IDF, cosine similarity, logistic regression, ranking metrics, all in one tested library |
| FastAPI + Pydantic | Fast API with automatic validation and free interactive docs at `/docs` |
| Anthropic Claude API (optional) | Real tool-use agent and natural writing; optional so the project is free to run |
| pytest | Simple tests, fixtures, a fake LLM client so tests are free and offline |
| ruff | Fast linting and formatting, keeps the code style consistent |
| Docker | Same environment everywhere; one command to run the service |
| GitHub Actions | Runs lint, tests, evaluation and a Docker smoke test on every push |

## 4. How the evaluation works

- **Precision** = of the skills we found, how many were correct. **Recall** = of the correct skills, how many we found.
- **NDCG@3** (normalised discounted cumulative gain): for each job, are the best CVs in the top 3? Higher-ranked mistakes cost more. 1.0 is perfect.
- **Top-1 accuracy**: for each CV, is its own role the best-scoring job?
- **ROC-AUC**: if you pick a random "same role" pair and a random "unrelated" pair, the probability that the first scores higher.
- **Leave-one-job-out**: to test learned weights fairly, train on 7 jobs and score the 8th, eight times. Never test on data you trained on.
- **Honest finding:** plain TF-IDF ranked slightly better on this synthetic data. Be ready to explain why (shared vocabulary in hand-written data) and why the combined score is still useful (explanations and gaps).

## 5. How to improve it (good practice tasks)

1. **Embeddings:** add `sentence-transformers` (`all-MiniLM-L6-v2`) as a fifth component and compare NDCG with and without it.
2. **More skills:** add 20 skills to the taxonomy, add tests for tricky aliases, and re-run the evaluation.
3. **PDF input:** accept PDF CVs with `pypdf` and add an upload endpoint.
4. **Real data:** find a public labelled resume-job dataset, check its license, and report results on it next to the synthetic ones.
5. **Live LLM evaluation:** run the Claude agent on the 16 eval CVs and measure how often the grounding check fails.
6. **Deploy:** put the Docker image on a free tier (Render, Fly.io or Hugging Face Spaces) and link it in the README.

## 6. Interview questions about this project

**Design**
1. Why is the LLM optional? What does the system do without it?
2. Walk me through what happens in one `/analyze` request.
3. Why did you use a `submit_report` tool instead of parsing the model's final text?
4. How does your agent recover when a tool fails? When the API fails?
5. Why do tools share an `AgentState` instead of passing texts as arguments?

**ML and metrics**
6. Explain TF-IDF and cosine similarity. Why `sublinear_tf`?
7. Why did TF-IDF alone beat your combined score on your evaluation set? Is that a problem?
8. What is NDCG and why is it better than accuracy for ranking?
9. Why leave-one-job-out instead of a random split?
10. Your learned weights did worse than hand-set weights. Why might that happen?

**Engineering**
11. How do you stop tests from calling a paid API?
12. How do you detect hallucinated skills? What would your check miss? (Example: a made-up company name or metric.)
13. How would you scale this to rank 10,000 CVs against one job?
14. How would you handle personal data in CVs (privacy, logging, GDPR)?
15. What would you change first if a recruiter said the scores feel wrong?

**Short answers to practise** (try them yourself first):
- Q11: an autouse pytest fixture deletes `ANTHROPIC_API_KEY`, and LLM tests use a fake client that plays back scripted responses.
- Q13: parse and vectorise CVs once and store the vectors; score with sparse matrix operations or an approximate nearest-neighbour index; only run the LLM on the top candidates.
- Q12: the check only knows skills in the taxonomy. It does not catch invented employers, job titles or numbers. A stronger check would compare every named entity and number in the letter with the CV.

## 7. Practical exercises

1. Add the skill "ROS" to the taxonomy so the computer vision posting finds it. Write a test first and watch it fail.
2. Change the weights so experience counts 0.30. Re-run `eval/evaluate.py`. What happened to NDCG, and why?
3. Write a test showing that a CV with all required skills scores at least 0.75 for a posting with no years requirement.
4. Add a `tone` field to `/analyze` that reaches the cover letter writer.
5. Read `ClaudeAgent.run()` and draw the message list after two rounds of tool calls.
