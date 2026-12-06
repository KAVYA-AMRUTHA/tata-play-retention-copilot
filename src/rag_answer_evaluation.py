
"""Evaluate grounded and ungrounded policy answers."""

import os

from unittest.mock import patch

import pandas as pd

import mock_llm

from src.config import OUTPUT_DIR

from src.rag_pipeline import (
    TOP_K,
    REJECTION_THRESHOLD,
    FALLBACK_ANSWER,
    get_default_collection,
    retrieve,
    answer,
    answer_ungrounded,
)

from src.rag_evaluation import (
    load_evaluation_questions,
)


OUTPUT_COLUMNS = [
    "question",
    "expected_file",
    "top1_source",
    "top1_similarity",
    "hit_at_3",
    "grounded_answer",
    "ungrounded_answer",
]


def normalise_text(text):
    """Normalise case and whitespace for fact matching."""

    return " ".join(
        str(text).lower().split()
    )


def contains_expected_fact(text, expected_fact):
    """Check whether an answer contains the expected fact."""

    return (
        normalise_text(expected_fact)
        in normalise_text(text)
    )


def evaluate_answers():
    """Run grounded and ungrounded experiments."""

    evaluation = load_evaluation_questions()

    collection = get_default_collection()

    rows = []

    grounded_correct = 0

    correct_rejections = 0

    facts_in_top3 = 0

    grounded_logical_calls = 0

    ungrounded_logical_calls = 0

    grounded_failures = []

    mock_llm.reset()

    print("=" * 70)
    print("D4 - GROUNDED VS UNGROUNDED ANSWERS")
    print("=" * 70)

    print(
        "Rejection threshold:",
        REJECTION_THRESHOLD,
    )

    for index, row in enumerate(
        evaluation.itertuples(index=False),
        start=1,
    ):

        question = row.question

        answerable = pd.notna(
            row.expected_file
        )

        results = retrieve(
            question,
            k=TOP_K,
            collection=collection,
        )

        top1 = results[0]

        top3_sources = [
            result["source"]
            for result in results
        ]

        hit_at_3 = (
            row.expected_file in top3_sources
            if answerable
            else False
        )

        accepted = (
            top1["similarity"]
            >= REJECTION_THRESHOLD
        )

        grounded_response, sources = answer(
            question,
            collection=collection,
        )

        if accepted:

            grounded_logical_calls += 1

        ungrounded_response = answer_ungrounded(
            question
        )

        ungrounded_logical_calls += 1

        if answerable:

            fact_in_context = any(
                contains_expected_fact(
                    result["text"],
                    row.expected_fact,
                )
                for result in results
            )

            fact_in_answer = contains_expected_fact(
                grounded_response,
                row.expected_fact,
            )

            facts_in_top3 += int(
                fact_in_context
            )

            grounded_correct += int(
                fact_in_answer
            )

            if not fact_in_answer:

                grounded_failures.append(
                    {
                        "question": question,
                        "expected_fact": row.expected_fact,
                        "answer": grounded_response,
                    }
                )

        else:

            fact_in_context = None

            fact_in_answer = None

            correct_rejections += int(
                grounded_response == FALLBACK_ANSWER
            )

        rows.append(
            {
                "question": question,
                "expected_file": row.expected_file,
                "top1_source": top1["source"],
                "top1_similarity": top1["similarity"],
                "hit_at_3": hit_at_3,
                "grounded_answer": grounded_response,
                "ungrounded_answer": ungrounded_response,
            }
        )

        print(f"\nQUESTION {index:02d}")
        print("-" * 70)

        print("Question:", question)

        print("Answerable:", answerable)

        print(
            "Top-1 similarity:",
            f"{top1['similarity']:.6f}",
        )

        print("Accepted:", accepted)

        print(
            "Expected file:",
            row.expected_file,
        )

        print(
            "Expected fact:",
            row.expected_fact,
        )

        print(
            "Expected fact in top-3 context:",
            fact_in_context,
        )

        print(
            "Grounded answer:",
            grounded_response,
        )

        print("Sources:", sources)

        print(
            "Grounded answer contains expected fact:",
            fact_in_answer,
        )

        print(
            "Ungrounded answer:",
            ungrounded_response,
        )

    output = pd.DataFrame(
        rows,
        columns=OUTPUT_COLUMNS,
    )

    unique_ungrounded = (
        output["ungrounded_answer"]
        .nunique()
    )

    ungrounded_correct = sum(
        contains_expected_fact(
            response,
            fact,
        )
        for response, fact in zip(
            output["ungrounded_answer"],
            evaluation["expected_fact"],
        )
        if pd.notna(fact)
    )

    print("\n" + "=" * 70)
    print("GROUNDED ANSWER EVALUATION SUMMARY")
    print("=" * 70)

    print("Total questions:", len(output))

    print("Answerable questions:", 12)

    print("Unanswerable questions:", 4)

    print(
        "Expected facts in top-3 chunks:",
        f"{facts_in_top3}/12",
    )

    print(
        "Correct grounded answers:",
        f"{grounded_correct}/12",
    )

    print(
        "Correct fallback responses:",
        f"{correct_rejections}/4",
    )

    print(
        "Grounded logical LLM calls:",
        grounded_logical_calls,
    )

    print(
        "Ungrounded logical LLM calls:",
        ungrounded_logical_calls,
    )

    print(
        "LLM calls avoided by rejection:",
        len(output) - grounded_logical_calls,
    )

    print(
        "Total logical LLM calls:",
        grounded_logical_calls
        + ungrounded_logical_calls,
    )

    print(
        "Unique ungrounded answers:",
        unique_ungrounded,
    )

    print(
        "Ungrounded answers containing expected fact:",
        f"{ungrounded_correct}/12",
    )

    print("\nUNGROUNDED RESPONSE DISTRIBUTION")

    print(
        output["ungrounded_answer"]
        .value_counts()
        .to_string()
    )

    if grounded_failures:

        print("\nGROUNDED ANSWER FAILURES")

        for failure in grounded_failures:

            print(failure)

    else:

        print("\nGrounded answer failures: 0")

    checks = {
        "Total questions": len(output) == 16,
        "Expected facts in top-3": facts_in_top3 == 12,
        "Grounded expected facts": grounded_correct == 12,
        "Correct fallback responses": correct_rejections == 4,
        "Grounded logical calls": grounded_logical_calls == 12,
        "Ungrounded logical calls": ungrounded_logical_calls == 16,
        "Same ungrounded answer": unique_ungrounded == 1,
    }

    print("\nREFERENCE CHECKS")

    for name, passed in checks.items():

        status = "PASS" if passed else "REVIEW"

        print(f"{name}: {status}")

    print(
        "Reference checks passed:",
        f"{sum(checks.values())}/{len(checks)}",
    )

    return output, checks


def save_and_validate_output(output):
    """Save and independently validate the required CSV."""

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    path = OUTPUT_DIR / "rag_eval.csv"

    output.to_csv(
        path,
        index=False,
        encoding="utf-8",
    )

    saved = pd.read_csv(path)

    original = load_evaluation_questions()

    assert saved.shape == (16, 7)

    assert saved.columns.tolist() == OUTPUT_COLUMNS

    assert saved["question"].is_unique

    assert (
        saved["question"].tolist()
        == original["question"].tolist()
    )

    assert saved["expected_file"].isna().sum() == 4

    required_non_null = [
        "question",
        "top1_source",
        "top1_similarity",
        "hit_at_3",
        "grounded_answer",
        "ungrounded_answer",
    ]

    assert (
        saved[required_non_null]
        .notna()
        .all()
        .all()
    )

    print("\n" + "=" * 70)
    print("RAG OUTPUT VALIDATION")
    print("=" * 70)

    print("Output file:", path)

    print("File size:", path.stat().st_size)

    print("Shape:", saved.shape)

    print("Columns:", saved.columns.tolist())

    print(
        "Unique questions:",
        saved["question"].nunique(),
    )

    print(
        "Missing expected files:",
        saved["expected_file"].isna().sum(),
    )

    print("Original question order preserved: True")

    print("CSV output validation: PASS")


def main():
    """Run the offline policy answer experiment."""

    with patch.dict(
        os.environ,
        {"LLM_MODE": "mock"},
    ):

        output, checks = evaluate_answers()

        save_and_validate_output(output)

    print("\n" + "=" * 70)

    if all(checks.values()):

        print("D4 GROUNDED ANSWER EVALUATION: PASS")

    else:

        print(
            "D4 GROUNDED ANSWER EVALUATION: "
            "REVIEW REQUIRED"
        )

    print("=" * 70)


if __name__ == "__main__":
    main()
