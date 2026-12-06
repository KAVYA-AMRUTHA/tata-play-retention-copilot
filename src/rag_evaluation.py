
"""Evaluate semantic policy retrieval and keyword matching."""

import re

import pandas as pd

import mock_llm

from src.config import RAW_DIR

from src.rag_pipeline import (
    TOP_K,
    load_policy_documents,
    get_default_collection,
    retrieve,
)


def load_evaluation_questions():
    """Load all original policy evaluation questions."""

    evaluation = pd.read_csv(
        RAW_DIR / "policy_eval.csv"
    )

    assert evaluation.shape == (16, 3)

    assert evaluation.columns.tolist() == [
        "question",
        "expected_file",
        "expected_fact",
    ]

    assert evaluation["question"].notna().all()

    assert evaluation["question"].is_unique

    answerable = evaluation["expected_file"].notna()

    assert answerable.sum() == 12

    assert (~answerable).sum() == 4

    assert (
        evaluation["expected_file"].isna()
        == evaluation["expected_fact"].isna()
    ).all()

    return evaluation


def extract_keywords(text):
    """Extract lowercase words excluding mock stop words."""

    words = set(
        re.findall(
            r"[a-z]+",
            text.lower(),
        )
    )

    return words - set(mock_llm.STOP)


def keyword_retrieve(question, documents):
    """Rank policy files by shared keyword count."""

    question_words = extract_keywords(question)

    scores = []

    for source, text in documents.items():

        document_words = extract_keywords(text)

        shared_words = (
            question_words & document_words
        )

        scores.append(
            {
                "source": source,
                "score": len(shared_words),
                "shared_words": sorted(shared_words),
            }
        )

    scores.sort(
        key=lambda item: (
            -item["score"],
            item["source"],
        )
    )

    return scores[0]


def evaluate_retrieval(
    evaluation=None,
    collection=None,
):
    """Evaluate semantic and keyword retrieval."""

    if evaluation is None:

        evaluation = load_evaluation_questions()

    if collection is None:

        collection = get_default_collection()

    documents = load_policy_documents()

    rows = []

    print("\n" + "=" * 70)
    print("POLICY RETRIEVAL EVALUATION")
    print("=" * 70)

    for index, row in enumerate(
        evaluation.itertuples(index=False),
        start=1,
    ):

        question = row.question

        answerable = pd.notna(
            row.expected_file
        )

        expected_file = (
            row.expected_file
            if answerable
            else None
        )

        expected_fact = (
            row.expected_fact
            if answerable
            else None
        )

        semantic_results = retrieve(
            question,
            k=TOP_K,
            collection=collection,
        )

        top1 = semantic_results[0]

        top3_sources = [
            result["source"]
            for result in semantic_results
        ]

        keyword_result = keyword_retrieve(
            question,
            documents,
        )

        top1_hit = (
            top1["source"] == expected_file
            if answerable
            else None
        )

        hit_at_3 = (
            expected_file in top3_sources
            if answerable
            else None
        )

        keyword_hit = (
            keyword_result["source"] == expected_file
            if answerable
            else None
        )

        rows.append(
            {
                "question_id": index,
                "question": question,
                "answerable": answerable,
                "expected_file": expected_file,
                "expected_fact": expected_fact,
                "top1_source": top1["source"],
                "top1_similarity": top1["similarity"],
                "top3_sources": top3_sources,
                "top1_hit": top1_hit,
                "hit_at_3": hit_at_3,
                "keyword_source": keyword_result[
                    "source"
                ],
                "keyword_score": keyword_result[
                    "score"
                ],
                "keyword_hit": keyword_hit,
                "shared_keywords": keyword_result[
                    "shared_words"
                ],
            }
        )

        print(f"\nQUESTION {index:02d}")
        print("-" * 70)

        print("Question:", question)

        print("Answerable:", answerable)

        print(
            "Expected policy:",
            expected_file,
        )

        print(
            "Expected fact:",
            expected_fact,
        )

        print(
            "Semantic top-1:",
            top1["source"],
        )

        print(
            "Top-1 similarity:",
            f"{top1['similarity']:.6f}",
        )

        print(
            "Semantic top-3:",
            top3_sources,
        )

        print("Top-1 hit:", top1_hit)

        print("Top-3 hit:", hit_at_3)

        print(
            "Keyword top-1:",
            keyword_result["source"],
        )

        print(
            "Keyword score:",
            keyword_result["score"],
        )

        print(
            "Shared keywords:",
            keyword_result["shared_words"],
        )

        print("Keyword hit:", keyword_hit)

    return pd.DataFrame(rows)


def summarise_retrieval(results):
    """Calculate retrieval accuracy and similarity statistics."""

    answerable = results.loc[
        results["answerable"]
    ].copy()

    unanswerable = results.loc[
        ~results["answerable"]
    ].copy()

    top1_correct = int(
        answerable["top1_hit"].sum()
    )

    top3_correct = int(
        answerable["hit_at_3"].sum()
    )

    keyword_correct = int(
        answerable["keyword_hit"].sum()
    )

    n_answerable = len(answerable)

    answerable_min = float(
        answerable["top1_similarity"].min()
    )

    answerable_max = float(
        answerable["top1_similarity"].max()
    )

    answerable_mean = float(
        answerable["top1_similarity"].mean()
    )

    unanswerable_min = float(
        unanswerable["top1_similarity"].min()
    )

    unanswerable_max = float(
        unanswerable["top1_similarity"].max()
    )

    metrics = {
        "Total questions": len(results),
        "Answerable questions": n_answerable,
        "Unanswerable questions": len(unanswerable),
        "Semantic top-1 correct": top1_correct,
        "Semantic top-3 correct": top3_correct,
        "Keyword top-1 correct": keyword_correct,
        "Semantic top-1 accuracy (%)": (
            top1_correct / n_answerable * 100
        ),
        "Semantic top-3 accuracy (%)": (
            top3_correct / n_answerable * 100
        ),
        "Keyword top-1 accuracy (%)": (
            keyword_correct / n_answerable * 100
        ),
        "Semantic improvement (percentage points)": (
            (top1_correct - keyword_correct)
            / n_answerable * 100
        ),
        "Answerable minimum similarity": answerable_min,
        "Answerable maximum similarity": answerable_max,
        "Answerable mean similarity": answerable_mean,
        "Unanswerable minimum similarity": unanswerable_min,
        "Unanswerable maximum similarity": unanswerable_max,
    }

    print("\n" + "=" * 70)
    print("RETRIEVAL PERFORMANCE SUMMARY")
    print("=" * 70)

    for key, value in metrics.items():

        if isinstance(value, float):

            print(f"{key}: {value:.6f}")

        else:

            print(f"{key}: {value}")

    print("\nANSWERABLE QUESTION SIMILARITIES")

    print(
        answerable[
            [
                "question_id",
                "expected_file",
                "top1_similarity",
                "top1_hit",
                "hit_at_3",
                "keyword_hit",
            ]
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    print("\nUNANSWERABLE QUESTION SIMILARITIES")

    print(
        unanswerable[
            [
                "question_id",
                "question",
                "top1_source",
                "top1_similarity",
            ]
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    print("\nKEYWORD BASELINE ERRORS")

    keyword_errors = answerable.loc[
        answerable["keyword_hit"] == False
    ]

    for row in keyword_errors.itertuples(
        index=False
    ):

        print("\nQuestion:", row.question)

        print("Expected:", row.expected_file)

        print("Keyword prediction:", row.keyword_source)

        print("Semantic prediction:", row.top1_source)

        print("Shared keywords:", row.shared_keywords)

    return metrics


def calibrate_threshold(results):
    """Choose a midpoint rejection threshold."""

    answerable = results.loc[
        results["answerable"]
    ]

    unanswerable = results.loc[
        ~results["answerable"]
    ]

    lowest_answerable = float(
        answerable["top1_similarity"].min()
    )

    highest_unanswerable = float(
        unanswerable["top1_similarity"].max()
    )

    threshold = (
        lowest_answerable
        + highest_unanswerable
    ) / 2.0

    separation_margin = (
        lowest_answerable
        - highest_unanswerable
    )

    accepted = (
        results["top1_similarity"] >= threshold
    )

    true_answerable = results["answerable"]

    true_accepts = int(
        (accepted & true_answerable).sum()
    )

    false_accepts = int(
        (accepted & ~true_answerable).sum()
    )

    true_rejects = int(
        (~accepted & ~true_answerable).sum()
    )

    false_rejects = int(
        (~accepted & true_answerable).sum()
    )

    closest_unanswerable = unanswerable.loc[
        unanswerable["top1_similarity"].idxmax()
    ]

    closest_answerable = answerable.loc[
        answerable["top1_similarity"].idxmin()
    ]

    print("\n" + "=" * 70)
    print("SIMILARITY THRESHOLD CALIBRATION")
    print("=" * 70)

    print(
        "Lowest answerable similarity:",
        f"{lowest_answerable:.6f}",
    )

    print(
        "Highest unanswerable similarity:",
        f"{highest_unanswerable:.6f}",
    )

    print(
        "Separation margin:",
        f"{separation_margin:.6f}",
    )

    print(
        "Calibrated rejection threshold:",
        f"{threshold:.6f}",
    )

    print(
        "Distance to lowest answerable:",
        f"{lowest_answerable - threshold:.6f}",
    )

    print(
        "Distance to highest unanswerable:",
        f"{threshold - highest_unanswerable:.6f}",
    )

    print("\nTHRESHOLD DECISIONS")

    print("True accepts:", true_accepts)

    print("False accepts:", false_accepts)

    print("True rejects:", true_rejects)

    print("False rejects:", false_rejects)

    print(
        "Threshold accuracy:",
        f"{(true_accepts + true_rejects) / len(results) * 100:.2f}%",
    )

    print("\nCLOSEST UNANSWERABLE QUESTION")

    print(
        "Question:",
        closest_unanswerable["question"],
    )

    print(
        "Retrieved source:",
        closest_unanswerable["top1_source"],
    )

    print(
        "Similarity:",
        f"{closest_unanswerable['top1_similarity']:.6f}",
    )

    print("\nLOWEST-SIMILARITY ANSWERABLE QUESTION")

    print(
        "Question:",
        closest_answerable["question"],
    )

    print(
        "Expected source:",
        closest_answerable["expected_file"],
    )

    print(
        "Similarity:",
        f"{closest_answerable['top1_similarity']:.6f}",
    )

    if separation_margin <= 0:

        print(
            "\nWARNING: Similarity ranges overlap. "
            "A single threshold cannot perfectly "
            "separate these evaluation questions."
        )

    elif separation_margin < 0.05:

        print(
            "\nWARNING: The separation margin is narrow. "
            "Embedding changes could affect borderline "
            "questions."
        )

    print("\nALL THRESHOLD DECISIONS")

    decisions = results[
        [
            "question_id",
            "answerable",
            "top1_similarity",
        ]
    ].copy()

    decisions["accepted"] = accepted

    decisions["correct_decision"] = (
        accepted == true_answerable
    )

    print(
        decisions.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    return threshold


def verify_reference_results(
    results,
    metrics,
    threshold,
):
    """Compare measured retrieval with assignment references."""

    print("\n" + "=" * 70)
    print("REFERENCE RESULT VERIFICATION")
    print("=" * 70)

    checks = [
        (
            "Total questions",
            metrics["Total questions"] == 16,
        ),
        (
            "Answerable questions",
            metrics["Answerable questions"] == 12,
        ),
        (
            "Unanswerable questions",
            metrics["Unanswerable questions"] == 4,
        ),
        (
            "Semantic top-1 correct",
            metrics["Semantic top-1 correct"] == 12,
        ),
        (
            "Semantic top-3 correct",
            metrics["Semantic top-3 correct"] == 12,
        ),
        (
            "Keyword baseline within tolerance",
            abs(
                metrics["Keyword top-1 correct"] - 9
            ) <= 1,
        ),
        (
            "Answerable minimum similarity",
            abs(
                metrics["Answerable minimum similarity"]
                - 0.334
            ) <= 0.05,
        ),
        (
            "Answerable maximum similarity",
            abs(
                metrics["Answerable maximum similarity"]
                - 0.637
            ) <= 0.05,
        ),
        (
            "Answerable mean similarity",
            abs(
                metrics["Answerable mean similarity"]
                - 0.51
            ) <= 0.05,
        ),
        (
            "Threshold near reference",
            abs(threshold - 0.32) <= 0.05,
        ),
    ]

    expected_unanswerable = [
        0.069,
        -0.047,
        0.295,
        0.304,
    ]

    actual_unanswerable = results.loc[
        ~results["answerable"],
        "top1_similarity",
    ].tolist()

    for index, (actual, expected) in enumerate(
        zip(
            actual_unanswerable,
            expected_unanswerable,
        ),
        start=1,
    ):

        checks.append(
            (
                f"Unanswerable similarity {index}",
                abs(actual - expected) <= 0.05,
            )
        )

    for name, passed in checks:

        status = "PASS" if passed else "REVIEW"

        print(f"{name}: {status}")

    passed_count = sum(
        passed
        for _, passed in checks
    )

    print(
        f"\nReference checks passed: "
        f"{passed_count}/{len(checks)}"
    )

    if passed_count == len(checks):

        print("All retrieval reference checks: PASS")

    else:

        print(
            "Some results differ from the reference. "
            "Actual measured results have been retained."
        )

    return passed_count == len(checks)


def main():
    """Execute retrieval evaluation and threshold calibration."""

    evaluation = load_evaluation_questions()

    collection = get_default_collection()

    results = evaluate_retrieval(
        evaluation=evaluation,
        collection=collection,
    )

    metrics = summarise_retrieval(results)

    threshold = calibrate_threshold(results)

    passed = verify_reference_results(
        results,
        metrics,
        threshold,
    )

    print("\n" + "=" * 70)

    if passed:

        print(
            "D4 RETRIEVAL EVALUATION "
            "AND CALIBRATION: PASS"
        )

    else:

        print(
            "D4 RETRIEVAL EVALUATION "
            "AND CALIBRATION: REVIEW REQUIRED"
        )

    print("=" * 70)


if __name__ == "__main__":
    main()
