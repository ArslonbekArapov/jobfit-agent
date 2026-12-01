"""Evaluate skill extraction and fit ranking on the hand-made dataset.

Run:  python eval/evaluate.py      (writes eval/results.json and eval/results.md)

What is measured
1. Skill extraction: precision / recall of the skills found in the 8 job
   postings against skills I annotated by hand (GOLD below).
2. Fit ranking: for 8 jobs x 16 CVs (128 pairs) with graded labels
   (2 same role, 1 adjacent role, 0 unrelated):
   - NDCG@3 per job (are the right CVs at the top?)
   - top-1 accuracy per CV (is the CV's own role its best-scoring job?)
   - ROC-AUC, same-role vs unrelated pairs
   compared with two simple baselines and with weights learned by logistic
   regression (leave-one-job-out, so no job is scored by weights fitted on it).

Limitation: the dataset is small and synthetic, written for this project. The
numbers show the method behaves sensibly; they are NOT a claim about accuracy
on real-world CVs.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ndcg_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from jobfit.parsing import parse_cv, parse_job_posting  # noqa: E402
from jobfit.scoring import DEFAULT_WEIGHTS, compute_components, score_fit  # noqa: E402

# Hand-annotated skills per posting (canonical names from skills.py).
GOLD = {
    "ml": {
        "required": {
            "machine learning",
            "python",
            "scikit-learn",
            "pytorch",
            "pandas",
            "sql",
            "docker",
            "rest api",
            "fastapi",
            "flask",
            "model deployment",
            "model evaluation",
        },
        "preferred": {"mlflow", "aws", "xgboost"},
    },
    "nlp": {
        "required": {
            "rag",
            "llm",
            "fine-tuning",
            "nlp",
            "python",
            "pytorch",
            "hugging face",
            "embeddings",
            "vector databases",
            "prompt engineering",
        },
        "preferred": {"ai agents", "fastapi"},
    },
    "cv": {
        "required": {"computer vision", "onnx", "python", "c++", "pytorch", "opencv", "deep learning"},
        "preferred": {"docker", "linux"},
    },
    "data": {
        "required": {"tableau", "statistics", "sql", "excel", "python", "pandas", "data visualization"},
        "preferred": {"dbt", "data warehousing"},
    },
    "backend": {
        "required": {"microservices", "java", "spring", "sql", "redis", "kafka", "rest api", "testing"},
        "preferred": {"kubernetes", "aws", "system design"},
    },
    "frontend": {"required": {"react", "typescript", "javascript", "html/css", "testing"}, "preferred": {"graphql"}},
    "devops": {
        "required": {"kubernetes", "ci/cd", "docker", "terraform", "aws", "gcp", "linux", "bash", "monitoring"},
        "preferred": {"python", "go"},
    },
    "mobile": {"required": {"ios", "swift", "rest api", "testing"}, "preferred": {"kotlin", "android", "flutter"}},
}

COMPONENTS = list(DEFAULT_WEIGHTS)


def load():
    data = ROOT / "data" / "eval"
    jobs = {p.stem: p.read_text(encoding="utf-8") for p in sorted((data / "jobs").glob("*.txt"))}
    cvs = {p.stem: p.read_text(encoding="utf-8") for p in sorted((data / "cvs").glob("*.txt"))}
    labels = json.loads((data / "labels.json").read_text(encoding="utf-8"))
    return jobs, cvs, labels


def eval_extraction(jobs: dict[str, str]) -> dict:
    tp = fp = fn = 0
    section_correct = section_total = 0
    per_job = {}
    for name, text in jobs.items():
        job = parse_job_posting(text)
        gold_all = GOLD[name]["required"] | GOLD[name]["preferred"]
        found = job.required_skills | job.preferred_skills
        tp += len(found & gold_all)
        fp += len(found - gold_all)
        fn += len(gold_all - found)
        for skill in found & gold_all:
            section_total += 1
            gold_req = skill in GOLD[name]["required"]
            section_correct += gold_req == (skill in job.required_skills)
        per_job[name] = {"missed": sorted(gold_all - found), "extra": sorted(found - gold_all)}
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    return {
        "precision": round(precision, 3),
        "recall": round(recall, 3),
        "f1": round(2 * precision * recall / (precision + recall), 3),
        "required_vs_preferred_accuracy": round(section_correct / section_total, 3),
        "per_job_errors": per_job,
    }


def ranking_metrics(scores: dict[tuple[str, str], float], labels: list[dict], jobs, cvs) -> dict:
    lab = {(r["job"], r["cv"]): r["label"] for r in labels}
    cv_names = sorted(cvs)
    job_names = sorted(jobs)
    ndcgs = []
    for j in job_names:
        y_true = np.array([[lab[(j, c)] for c in cv_names]])
        y_score = np.array([[scores[(j, c)] for c in cv_names]])
        ndcgs.append(ndcg_score(y_true, y_score, k=3))
    top1 = []
    for c in cv_names:
        best = max(job_names, key=lambda j: scores[(j, c)])
        top1.append(lab[(best, c)] == 2)
    pairs = [(scores[k], v) for k, v in lab.items() if v != 1]
    auc = roc_auc_score([v == 2 for _, v in pairs], [s for s, _ in pairs])
    return {
        "ndcg@3": round(float(np.mean(ndcgs)), 3),
        "top1_accuracy": round(float(np.mean(top1)), 3),
        "auc_same_vs_unrelated": round(float(auc), 3),
    }


def main() -> None:
    jobs, cvs, labels = load()
    parsed_jobs = {k: parse_job_posting(v) for k, v in jobs.items()}
    parsed_cvs = {k: parse_cv(v) for k, v in cvs.items()}

    t0 = time.perf_counter()
    full, comps = {}, {}
    for j, job in parsed_jobs.items():
        for c, cv in parsed_cvs.items():
            full[(j, c)] = score_fit(job, cv).score
            comps[(j, c)] = compute_components(job, cv)[0]
    ms_per_pair = 1000 * (time.perf_counter() - t0) / len(full) / 2  # two passes above

    results = {"dataset": {"jobs": len(jobs), "cvs": len(cvs), "pairs": len(labels)}}
    results["skill_extraction"] = eval_extraction(jobs)
    results["ranking"] = {
        "jobfit_score (default weights)": ranking_metrics(full, labels, jobs, cvs),
        "baseline: tf-idf similarity only": ranking_metrics(
            {k: v["text_similarity"] for k, v in comps.items()}, labels, jobs, cvs
        ),
        "baseline: required-skill coverage only": ranking_metrics(
            {k: v["required_coverage"] for k, v in comps.items()}, labels, jobs, cvs
        ),
    }

    # Learned weights, leave-one-job-out so every job is scored by a model that never saw it.
    lab = {(r["job"], r["cv"]): r["label"] for r in labels}
    learned = {}
    for held_out in jobs:
        train = [k for k in comps if k[0] != held_out]
        X = np.array([[comps[k][n] for n in COMPONENTS] for k in train])
        y = np.array([lab[k] == 2 for k in train])
        model = LogisticRegression(class_weight="balanced", max_iter=1000).fit(X, y)
        for k in comps:
            if k[0] == held_out:
                learned[k] = float(model.predict_proba([[comps[k][n] for n in COMPONENTS]])[0, 1])
    results["ranking"]["logistic regression (leave-one-job-out)"] = ranking_metrics(learned, labels, jobs, cvs)
    full_model = LogisticRegression(class_weight="balanced", max_iter=1000).fit(
        np.array([[comps[k][n] for n in COMPONENTS] for k in comps]), np.array([lab[k] == 2 for k in comps])
    )
    results["learned_coefficients"] = {
        n: round(float(w), 2) for n, w in zip(COMPONENTS, full_model.coef_[0], strict=True)
    }

    by_label = {0: [], 1: [], 2: []}
    for k, s in full.items():
        by_label[lab[k]].append(s)
    results["mean_score_by_label"] = {str(k): round(float(np.mean(v)), 3) for k, v in by_label.items()}
    results["ms_per_pair"] = round(ms_per_pair, 2)

    out = ROOT / "eval"
    (out / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    lines = [
        "# Evaluation results",
        "",
        "Generated by `python eval/evaluate.py`. Synthetic, hand-labelled data: see the README for limits.",
        "",
        f"Dataset: {len(jobs)} job postings, {len(cvs)} CVs, {len(labels)} labelled pairs.",
        "",
        "## Skill extraction (vs. hand annotation)",
        "",
        "| metric | value |",
        "|---|---|",
    ]
    for k in ["precision", "recall", "f1", "required_vs_preferred_accuracy"]:
        lines.append(f"| {k} | {results['skill_extraction'][k]} |")
    lines += [
        "",
        "## Ranking",
        "",
        "| method | NDCG@3 | top-1 accuracy | AUC (same vs unrelated) |",
        "|---|---|---|---|",
    ]
    for name, m in results["ranking"].items():
        lines.append(f"| {name} | {m['ndcg@3']} | {m['top1_accuracy']} | {m['auc_same_vs_unrelated']} |")
    lines += [
        "",
        "Mean fit score by label: " + ", ".join(f"{k} = {v}" for k, v in results["mean_score_by_label"].items()),
        "",
        f"Speed: {results['ms_per_pair']} ms per CV-job pair (offline scoring, one CPU).",
    ]
    (out / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print("\nExtraction errors per job:", json.dumps(results["skill_extraction"]["per_job_errors"], indent=1))
    print("Learned coefficients:", results["learned_coefficients"])


if __name__ == "__main__":
    main()
