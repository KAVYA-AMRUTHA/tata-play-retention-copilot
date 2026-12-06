
"""Compare policy retrieval using two chunk configurations."""

import os

from collections import Counter
from unittest.mock import patch

import chromadb
import pandas as pd

from chromadb.utils.embedding_functions import (
    SentenceTransformerEmbeddingFunction,
)

import mock_llm

from src.rag_pipeline import (
    TOP_K,
    REJECTION_THRESHOLD,
    FALLBACK_ANSWER,
    build_policy_chunks,
    get_default_collection,
    retrieve,
    answer,
)

from src.rag_evaluation import (
    load_evaluation_questions,
)

from src.rag_answer_evaluation import (
    contains_expected_fact,
)


def build_small_collection():
    """Build a separate cosine collection using 200/30 chunks."""

    chunks = build_policy_chunks(
        size=200,
        overlap=30,
    )

    print("\n" + "=" * 70)
    print("ALTERNATIVE DOCUMENT CHUNKING")
    print("=" * 70)

    print("Chunk size: 200")
    print("Chunk overlap: 30")
    print("Step size: 170")

    distribution = Counter(
        chunk["metadata"]["source"]
        for chunk in chunks
    )

    for source, count in sorted(
        distribution.items()
    ):

        print(f"{source}: {count}")

    print("Total chunks:", len(chunks))

    assert len(chunks) == 25

    embedding_function = (
        SentenceTransformerEmbeddingFunction(
            model_name="all-MiniLM-L6-v2"
        )
    )

    client = chromadb.Client()

    collection = client.get_or_create_collection(
        name="tataplay_policies_200_30",
        configuration={
            "hnsw": {
                "space": "cosine",
            },
        },
        embedding_function=embedding_function,
    )

    collection.upsert(
        ids=[
            chunk["id"]
            for chunk in chunks
        ],
        documents=[
            chunk["text"]
            for chunk in chunks
        ],
        metadatas=[
            chunk["metadata"]
            for chunk in chunks
        ],
    )

    assert collection.count() == 25

    print(
        "Stored chunks:",
        collection.count(),
    )

    print("Alternative vector store: PASS")

    return collection


def evaluate_configuration(
    collection,
    chunk_size,
    overlap,
):
    """Evaluate all twelve answerable policy questions."""

    evaluation = load_evaluation_questions()

    evaluation = evaluation.loc[
        evaluation["expected_file"].notna()
    ].copy()

    assert len(evaluation) == 12

    mock_llm.reset()

    rows = []

    print("\n" + "=" * 70)

    print(
        f"CHUNK CONFIGURATION: "
        f"{chunk_size}/{overlap}"
    )

    print("=" * 70)

    print(
        "Stored chunks:",
        collection.count(),
    )

    print(
        "Rejection threshold:",
        REJECTION_THRESHOLD,
    )

    for index, row in enumerate(
        evaluation.itertuples(index=False),
        start=1,
    ):

        results = retrieve(
            row.question,
            k=TOP_K,
            collection=collection,
        )

        top1 = results[0]

        top3_sources = [
            result["source"]
            for result in results
        ]

        correct_file_in_top3 = (
            row.expected_file
            in top3_sources
        )

        fact_in_top3 = any(
            contains_expected_fact(
                result["text"],
                row.expected_fact,
            )
            for result in results
        )

        response, sources = answer(
            row.question,
            collection=collection,
            threshold=REJECTION_THRESHOLD,
        )

        fact_in_answer = (
            contains_expected_fact(
                response,
                row.expected_fact,
            )
        )

        accepted = (
            top1["similarity"]
            >= REJECTION_THRESHOLD
        )

        rows.append(
            {
                "question_id": index,
                "question": row.question,
                "expected_file": row.expected_file,
                "expected_fact": row.expected_fact,
                "top1_source": top1["source"],
                "top1_similarity": top1["similarity"],
                "correct_file_in_top3": (
                    correct_file_in_top3
                ),
                "fact_in_top3": fact_in_top3,
                "fact_in_answer": fact_in_answer,
                "accepted": accepted,
                "grounded_answer": response,
            }
        )

        print(f"\nQUESTION {index:02d}")
        print("-" * 70)

        print("Question:", row.question)

        print(
            "Expected fact:",
            row.expected_fact,
        )

        print(
            "Expected policy:",
            row.expected_file,
        )

        print(
            "Top-1 similarity:",
            f"{top1['similarity']:.6f}",
        )

        print("Top-3 sources:", top3_sources)

        print(
            "Correct file in top-3:",
            correct_file_in_top3,
        )

        print(
            "Expected fact in top-3:",
            fact_in_top3,
        )

        print("Accepted:", accepted)

        print("Grounded answer:", response)

        print("Sources:", sources)

        print(
            "Expected fact in answer:",
            fact_in_answer,
        )

        if not fact_in_answer:

            print("\nRETRIEVED CHUNKS")

            for rank, result in enumerate(
                results,
                start=1,
            ):

                print(
                    f"\nRank {rank}: "
                    f"{result['source']}"
                )

                print(
                    "Similarity:",
                    f"{result['similarity']:.6f}",
                )

                print("Text:", result["text"])

    details = pd.DataFrame(rows)

    metrics = {
        "Chunk size": chunk_size,
        "Overlap": overlap,
        "Chunk count": collection.count(),
        "Correct files in top-3": int(
            details["correct_file_in_top3"].sum()
        ),
        "Expected facts in top-3": int(
            details["fact_in_top3"].sum()
        ),
        "Correct grounded answers": int(
            details["fact_in_answer"].sum()
        ),
        "Accepted questions": int(
            details["accepted"].sum()
        ),
        "Rejected questions": int(
            (~details["accepted"]).sum()
        ),
        "Fallback answers": int(
            (
                details["grounded_answer"]
                == FALLBACK_ANSWER
            ).sum()
        ),
    }

    return metrics, details


def compare_configurations(
    original_metrics,
    small_metrics,
    original_details,
    small_details,
):
    """Print the comparison and identify lost information."""

    comparison = pd.DataFrame(
        [
            original_metrics,
            small_metrics,
        ],
        index=[
            "400/60",
            "200/30",
        ],
    ).T

    print("\n" + "=" * 70)
    print("CHUNK SIZE COMPARISON")
    print("=" * 70)

    print(comparison.to_string())

    print("\nQUESTION-LEVEL COMPARISON")

    question_comparison = pd.DataFrame(
        {
            "question_id": original_details[
                "question_id"
            ],
            "expected_fact": original_details[
                "expected_fact"
            ],
            "400_fact_retrieved": original_details[
                "fact_in_top3"
            ],
            "200_fact_retrieved": small_details[
                "fact_in_top3"
            ],
            "400_answer_correct": original_details[
                "fact_in_answer"
            ],
            "200_answer_correct": small_details[
                "fact_in_answer"
            ],
        }
    )

    print(
        question_comparison.to_string(
            index=False
        )
    )

    lost_facts = small_details.loc[
        ~small_details["fact_in_top3"]
    ]

    failed_answers = small_details.loc[
        ~small_details["fact_in_answer"]
    ]

    print("\nFACTS LOST FROM RETRIEVED CONTEXT")

    for row in lost_facts.itertuples(
        index=False
    ):

        print("\nQuestion:", row.question)

        print("Expected fact:", row.expected_fact)

        print(
            "Top-1 similarity:",
            f"{row.top1_similarity:.6f}",
        )

    print("\nFAILED GROUNDED ANSWERS")

    for row in failed_answers.itertuples(
        index=False
    ):

        print("\nQuestion:", row.question)

        print("Expected fact:", row.expected_fact)

        print("Actual answer:", row.grounded_answer)

        print(
            "Fact present in retrieved context:",
            row.fact_in_top3,
        )

        print(
            "Passed similarity threshold:",
            row.accepted,
        )

    original_retrieval_accuracy = (
        original_metrics["Expected facts in top-3"]
        / 12 * 100
    )

    small_retrieval_accuracy = (
        small_metrics["Expected facts in top-3"]
        / 12 * 100
    )

    original_answer_accuracy = (
        original_metrics["Correct grounded answers"]
        / 12 * 100
    )

    small_answer_accuracy = (
        small_metrics["Correct grounded answers"]
        / 12 * 100
    )

    print("\nACCURACY COMPARISON")

    print(
        "Original fact retrieval accuracy:",
        f"{original_retrieval_accuracy:.2f}%",
    )

    print(
        "Small chunk fact retrieval accuracy:",
        f"{small_retrieval_accuracy:.2f}%",
    )

    print(
        "Fact retrieval accuracy reduction:",
        f"{original_retrieval_accuracy - small_retrieval_accuracy:.2f} percentage points",
    )

    print(
        "Original grounded answer accuracy:",
        f"{original_answer_accuracy:.2f}%",
    )

    print(
        "Small chunk grounded answer accuracy:",
        f"{small_answer_accuracy:.2f}%",
    )

    print(
        "Grounded answer accuracy reduction:",
        f"{original_answer_accuracy - small_answer_accuracy:.2f} percentage points",
    )


def verify_reference_results(
    original_metrics,
    small_metrics,
):
    """Compare measured results with assignment references."""

    checks = {
        "Original chunk count": (
            original_metrics["Chunk count"] == 13
        ),
        "Alternative chunk count": (
            small_metrics["Chunk count"] == 25
        ),
        "Original retrieved facts": (
            original_metrics[
                "Expected facts in top-3"
            ] == 12
        ),
        "Alternative retrieved facts": (
            small_metrics[
                "Expected facts in top-3"
            ] == 11
        ),
        "Original grounded answers": (
            original_metrics[
                "Correct grounded answers"
            ] == 12
        ),
        "Alternative grounded answers": (
            small_metrics[
                "Correct grounded answers"
            ] == 8
        ),
    }

    print("\n" + "=" * 70)
    print("CHUNK EXPERIMENT REFERENCE CHECKS")
    print("=" * 70)

    for name, passed in checks.items():

        status = "PASS" if passed else "REVIEW"

        print(f"{name}: {status}")

    print(
        "\nReference checks passed:",
        f"{sum(checks.values())}/{len(checks)}",
    )

    return all(checks.values())


def main():
    """Execute both chunk configurations in offline mode."""

    with patch.dict(
        os.environ,
        {"LLM_MODE": "mock"},
    ):

        original_collection = (
            get_default_collection()
        )

        original_metrics, original_details = (
            evaluate_configuration(
                original_collection,
                chunk_size=400,
                overlap=60,
            )
        )

        small_collection = (
            build_small_collection()
        )

        small_metrics, small_details = (
            evaluate_configuration(
                small_collection,
                chunk_size=200,
                overlap=30,
            )
        )

        compare_configurations(
            original_metrics,
            small_metrics,
            original_details,
            small_details,
        )

        passed = verify_reference_results(
            original_metrics,
            small_metrics,
        )

        assert original_collection.count() == 13

        assert small_collection.count() == 25

        print(
            "\nOriginal collection preserved: PASS"
        )

    print("\n" + "=" * 70)

    if passed:

        print("D4 CHUNK SIZE EXPERIMENT: PASS")

    else:

        print(
            "D4 CHUNK SIZE EXPERIMENT: "
            "REVIEW REQUIRED"
        )

        print(
            "Actual measured results retained."
        )

    print("=" * 70)


if __name__ == "__main__":
    main()
