"""Retention Copilot integration for priority subscribers."""
import json
import os

from collections import Counter
from unittest.mock import patch

import mock_llm
from typing import Literal

from pydantic import BaseModel

from langchain_core.output_parsers import (
    PydanticOutputParser,
)

from langchain_core.exceptions import (
    OutputParserException,
)

from src.rag_pipeline import (
    retrieve,
    load_policy_documents,
)

from src.llm_client import call_llm
import sqlite3

from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from src.config import (
    DB_PATH,
    OUTPUT_DIR,
    FEATURE_COLUMNS,
    WINDOW_START,
    AS_OF_DATE,
)

from src.features import build_features


MODEL_PATH = OUTPUT_DIR / "churn_model.joblib"

PRIORITY_PATH = OUTPUT_DIR / "retention_priority.csv"

SEGMENTS_PATH = OUTPUT_DIR / "segments.csv"

HIGH_RISK_THRESHOLD = 0.40

MEDIUM_RISK_THRESHOLD = 0.20


@lru_cache(maxsize=1)
def load_churn_model():
    """Load the saved Part B churn pipeline."""

    model = joblib.load(MODEL_PATH)

    assert model.n_features_in_ == len(
        FEATURE_COLUMNS
    )

    assert list(model.feature_names_in_) == (
        FEATURE_COLUMNS
    )

    assert list(model.classes_) == [0, 1]

    return model


@lru_cache(maxsize=1)
def load_priority_subscribers():
    """Load the Part C priority subscriber list."""

    priority = pd.read_csv(PRIORITY_PATH)

    assert len(priority) == 15

    assert priority["subscriber_id"].is_unique

    assert priority["churn_probability"].between(
        0, 1
    ).all()

    return priority


@lru_cache(maxsize=1)
def load_segments():
    """Load subscriber segment assignments."""

    segments = pd.read_csv(SEGMENTS_PATH)

    assert len(segments) == 2400

    assert segments["subscriber_id"].is_unique

    assert segments["segment_name"].notna().all()

    return segments


def get_subscriber_data(subscriber_id):
    """Read subscriber details and recharge history from SQLite."""

    with sqlite3.connect(DB_PATH) as conn:

        subscribers = pd.read_sql_query(
            """
            SELECT *
            FROM subscribers
            WHERE subscriber_id = ?
            """,
            conn,
            params=(subscriber_id,),
        )

        if len(subscribers) != 1:

            raise ValueError(
                f"Subscriber not found or not unique: "
                f"{subscriber_id}"
            )

        recharges = pd.read_sql_query(
            """
            SELECT *
            FROM recharges
            WHERE subscriber_id = ?
            ORDER BY recharge_date, recharge_id
            """,
            conn,
            params=(subscriber_id,),
        )

        sql_facts = pd.read_sql_query(
            """
            SELECT
                s.tenure_months,
                COUNT(r.recharge_id)
                    AS failed_recharges_6m
            FROM subscribers AS s
            LEFT JOIN recharges AS r
                ON s.subscriber_id = r.subscriber_id
                AND r.status = 'failed'
                AND r.recharge_date BETWEEN ? AND ?
            WHERE s.subscriber_id = ?
            GROUP BY
                s.subscriber_id,
                s.tenure_months
            """,
            conn,
            params=(
                WINDOW_START,
                AS_OF_DATE,
                subscriber_id,
            ),
        )

    # Convert SQLite NULL values to NumPy NaN.

    subscribers = subscribers.replace(
        {None: np.nan}
    )

    recharges = recharges.replace(
        {None: np.nan}
    )

    assert len(sql_facts) == 1

    return subscribers, recharges, sql_facts


def reconstruct_subscriber_features(subscriber_id):
    """Reuse the shared Part B feature-building function."""

    subscribers, recharges, sql_facts = (
        get_subscriber_data(subscriber_id)
    )

    feature_row = build_features(
        subscribers=subscribers,
        recharges=recharges,
    )

    assert len(feature_row) == 1

    tenure = int(
        feature_row.iloc[0]["tenure_months"]
    )

    n_failed = int(
        feature_row.iloc[0]["n_failed_6m"]
    )

    # Independently verify the reconstructed
    # values against the SQL aggregation.

    assert tenure == int(
        sql_facts.iloc[0]["tenure_months"]
    )

    assert n_failed == int(
        sql_facts.iloc[0]["failed_recharges_6m"]
    )

    X = feature_row[
        FEATURE_COLUMNS
    ].copy()

    X = X.replace({None: np.nan})

    assert X.shape == (1, 16)

    assert X.columns.tolist() == FEATURE_COLUMNS

    assert "subscriber_id" not in X.columns

    assert "churned" not in X.columns

    assert "closure_request_logged" not in X.columns

    assert "next_cycle_recharge_inr" not in X.columns

    return X, tenure, n_failed


def get_priority_row(subscriber_id):
    """Find the subscriber in the priority list."""

    priority = load_priority_subscribers()

    row = priority.loc[
        priority["subscriber_id"] == subscriber_id
    ]

    if len(row) != 1:

        raise ValueError(
            f"Subscriber is not in the priority list: "
            f"{subscriber_id}"
        )

    return row.iloc[0]


def get_subscriber_segment(subscriber_id):
    """Read the subscriber's Part C segment."""

    segments = load_segments()

    row = segments.loc[
        segments["subscriber_id"] == subscriber_id
    ]

    if len(row) != 1:

        raise ValueError(
            f"Segment not found: {subscriber_id}"
        )

    return str(
        row.iloc[0]["segment_name"]
    )


def assign_risk_band(probability):
    """Assign the required D5 risk band."""

    probability = float(probability)

    if not 0 <= probability <= 1:

        raise ValueError(
            "Churn probability must be between 0 and 1."
        )

    if probability >= HIGH_RISK_THRESHOLD:

        return "High"

    if probability >= MEDIUM_RISK_THRESHOLD:

        return "Medium"

    return "Low"


def build_subscriber_facts(subscriber_id):
    """Reconstruct and validate facts for a retention brief."""

    priority_row = get_priority_row(
        subscriber_id
    )

    X, tenure, n_failed = (
        reconstruct_subscriber_features(
            subscriber_id
        )
    )

    model = load_churn_model()

    probability = float(
        model.predict_proba(X)[0, 1]
    )

    stored_probability = float(
        priority_row["churn_probability"]
    )

    probability_matches = (
        round(probability, 4)
        == round(stored_probability, 4)
    )

    if not probability_matches:

        raise ValueError(
            f"Probability mismatch for {subscriber_id}: "
            f"stored={stored_probability:.8f}, "
            f"rescored={probability:.8f}"
        )

    risk_band = assign_risk_band(
        probability
    )

    segment = get_subscriber_segment(
        subscriber_id
    )

    assert segment == str(
        priority_row["segment_name"]
    )

    return {
        "subscriber_id": str(subscriber_id),
        "churn_probability": probability,
        "stored_churn_probability": stored_probability,
        "probability_matches_4dp": probability_matches,
        "risk_band": risk_band,
        "tenure_months": int(tenure),
        "failed_recharges_6m": int(n_failed),
        "segment": segment,
    }


def demonstrate_risk_boundaries():
    """Validate the exact risk-band boundaries."""

    cases = [
        (0.00, "Low"),
        (0.199999, "Low"),
        (0.20, "Medium"),
        (0.399999, "Medium"),
        (0.40, "High"),
        (1.00, "High"),
    ]

    print("=" * 70)
    print("D5 - RISK BAND BOUNDARY TESTS")
    print("=" * 70)

    for probability, expected in cases:

        actual = assign_risk_band(
            probability
        )

        assert actual == expected

        print(
            f"{probability:.6f} -> "
            f"{actual}: PASS"
        )

    print("\nRisk band boundary tests: PASS")


def demonstrate_feature_reconstruction():
    """Validate feature reconstruction for one subscriber."""

    subscriber_id = "TP00798"

    X, tenure, n_failed = (
        reconstruct_subscriber_features(
            subscriber_id
        )
    )

    print("\n" + "=" * 70)
    print("SQLITE FEATURE RECONSTRUCTION")
    print("=" * 70)

    print("Subscriber:", subscriber_id)

    print("Feature shape:", X.shape)

    print("\nRECONSTRUCTED FEATURES")

    print(X.T.to_string(header=False))

    print("\nMISSING FEATURE VALUES")

    print(X.isna().sum().to_string())

    print("\nTenure:", tenure)

    print("Failed recharges:", n_failed)

    print("SQL consistency checks: PASS")

    print("Leakage exclusion checks: PASS")

    print("Feature reconstruction: PASS")


def verify_all_priority_subscribers():
    """Re-score all fifteen priority subscribers."""

    priority = load_priority_subscribers()

    rows = []

    print("\n" + "=" * 70)
    print("D5 - PRIORITY SUBSCRIBER RE-SCORING")
    print("=" * 70)

    for subscriber_id in priority["subscriber_id"]:

        facts = build_subscriber_facts(
            subscriber_id
        )

        rows.append(facts)

        print(
            f"{subscriber_id}: "
            f"stored="
            f"{facts['stored_churn_probability']:.6f}, "
            f"rescored="
            f"{facts['churn_probability']:.6f}, "
            f"band={facts['risk_band']}, "
            f"match=PASS"
        )

    results = pd.DataFrame(rows)

    results["absolute_difference"] = (
        results["churn_probability"]
        - results["stored_churn_probability"]
    ).abs()

    assert len(results) == 15

    assert results["subscriber_id"].is_unique

    assert results[
        "probability_matches_4dp"
    ].all()

    print("\nVERIFIED SUBSCRIBER FACTS")

    print(
        results.to_string(
            index=False
        )
    )

    print("\nRISK BAND DISTRIBUTION")

    print(
        results["risk_band"]
        .value_counts()
        .reindex(
            ["High", "Medium", "Low"],
            fill_value=0,
        )
        .to_string()
    )

    print("\nSEGMENT DISTRIBUTION")

    print(
        results["segment"]
        .value_counts()
        .to_string()
    )

    print("\nVALIDATION SUMMARY")

    print("Subscribers:", len(results))

    print(
        "Matching probabilities:",
        results["probability_matches_4dp"].sum(),
    )

    print(
        "Maximum absolute probability difference:",
        f"{results['absolute_difference'].max():.12f}",
    )

    print("SQL fact consistency: PASS")

    print("Segment consistency: PASS")

    print("Probability verification: PASS")

    return results



class RetentionBrief(BaseModel):
    """Validated structured retention recommendation."""

    subscriber_id: str

    risk_band: Literal[
        "High",
        "Medium",
        "Low",
    ]

    recommended_action: str

    policy_source: str


MAX_BRIEF_RETRIES = 2

RETENTION_SYSTEM_PROMPT = (
    "RETENTION BRIEF.\n"
    "You are a Tata Play subscriber retention assistant.\n"
    "Use only the supplied subscriber facts and policy context.\n"
    "Follow the retention policy eligibility rules.\n"
    "Do not invent offers or policy conditions.\n"
    "Return exactly one JSON object only.\n"
    "Do not include Markdown or additional explanations."
)


def build_retention_query(facts):
    """Construct the required policy retrieval query."""

    return (
        f"retention offer for a "
        f"{facts['risk_band']} risk subscriber "
        f"with {int(facts['tenure_months'])} "
        f"months tenure and "
        f"{int(facts['failed_recharges_6m'])} "
        f"failed recharges"
    )


def retrieve_retention_context(facts):
    """Retrieve the three most relevant policy chunks."""

    query = build_retention_query(facts)

    chunks = retrieve(query, k=3)

    if len(chunks) != 3:

        raise ValueError(
            "Expected exactly three policy chunks."
        )

    valid_sources = set(
        load_policy_documents().keys()
    )

    for chunk in chunks:

        if chunk["source"] not in valid_sources:

            raise ValueError(
                "Unknown retrieved policy source."
            )

    return query, chunks


def format_retention_context(chunks):
    """Format retrieved policy chunks with source labels."""

    return "\n\n".join(
        f"[{chunk['source']}]\n"
        f"{chunk['text']}"
        for chunk in chunks
    )


def build_retention_messages(facts, chunks):
    """Construct the exact retention brief prompt."""

    parser = PydanticOutputParser(
        pydantic_object=RetentionBrief
    )

    system_message = (
        RETENTION_SYSTEM_PROMPT
        + "\n\n"
        + parser.get_format_instructions()
    )

    context = format_retention_context(
        chunks
    )

    user_message = (
        "FACTS:\n"
        f"subscriber_id: {facts['subscriber_id']}\n"
        f"risk_band: {facts['risk_band']}\n"
        f"tenure_months: {int(facts['tenure_months'])}\n"
        f"failed_recharges_6m: "
        f"{int(facts['failed_recharges_6m'])}\n"
        f"segment: {facts['segment']}\n"
        "\n"
        "POLICY CONTEXT:\n"
        f"{context}"
    )

    return [
        {
            "role": "system",
            "content": system_message,
        },
        {
            "role": "user",
            "content": user_message,
        },
    ]


def demonstrate_retention_prompt():
    """Verify retrieval and prompt construction."""

    subscriber_id = "TP00798"

    facts = build_subscriber_facts(
        subscriber_id
    )

    query, chunks = (
        retrieve_retention_context(facts)
    )

    messages = build_retention_messages(
        facts,
        chunks,
    )

    print("\n" + "=" * 70)
    print("D5 - RETENTION POLICY RETRIEVAL")
    print("=" * 70)

    print("Subscriber:", subscriber_id)

    print("\nRetrieval query:")
    print(query)

    print("\nRetrieved policy chunks:")

    for rank, chunk in enumerate(
        chunks,
        start=1,
    ):

        print(
            f"\nRank {rank}: "
            f"{chunk['source']}"
        )

        print(
            "Similarity:",
            f"{chunk['similarity']:.6f}",
        )

        print("Text:", chunk["text"])

    print("\n" + "=" * 70)
    print("RETENTION SYSTEM MESSAGE")
    print("=" * 70)

    print(messages[0]["content"])

    print("\n" + "=" * 70)
    print("RETENTION USER MESSAGE")
    print("=" * 70)

    print(messages[1]["content"])

    assert messages[0]["content"].startswith(
        "RETENTION BRIEF"
    )

    assert messages[1]["content"].startswith(
        "FACTS:\n"
    )

    assert "\n\nPOLICY CONTEXT:\n" in (
        messages[1]["content"]
    )

    assert "tenure_months: 13\n" in (
        messages[1]["content"]
    )

    assert "failed_recharges_6m: 3\n" in (
        messages[1]["content"]
    )

    assert len(chunks) == 3

    assert any(
        chunk["source"]
        == "retention_offers_policy.txt"
        for chunk in chunks
    )

    print("\nPolicy retrieval: PASS")

    print("Prompt structure: PASS")

    print("Integer formatting: PASS")

    print("D5 RETENTION PROMPT VALIDATION: PASS")

RETENTION_BRIEFS_PATH = OUTPUT_DIR / 'retention_briefs.jsonl'
RETENTION_POLICY_SOURCE = 'retention_offers_policy.txt'
SETUP_CALL_ACTION = 'Offer an auto-renew setup call and a 7 day grace extension.'
LOYALTY_DISCOUNT_ACTION = 'Offer a loyalty discount of 15 percent on the next three recharges.'
FREE_ADDON_ACTION = 'Offer a free add-on pack for 2 months.'
NO_OFFER_ACTION = 'No retention offer applies; keep monitoring the account.'


def expected_retention_action(facts):
    if facts['risk_band'] != 'High':
        return NO_OFFER_ACTION
    if facts['failed_recharges_6m'] >= 3:
        return SETUP_CALL_ACTION
    if facts['tenure_months'] >= 12:
        return LOYALTY_DISCOUNT_ACTION
    return FREE_ADDON_ACTION


def validate_brief_consistency(brief, facts, chunks):
    if brief.subscriber_id != facts['subscriber_id']:
        raise ValueError('Subscriber ID mismatch')
    if brief.risk_band != facts['risk_band']:
        raise ValueError('Risk band mismatch')
    if brief.policy_source not in load_policy_documents():
        raise ValueError('Unknown policy source')
    if brief.policy_source not in {c['source'] for c in chunks}:
        raise ValueError('Policy source was not retrieved')
    if brief.policy_source != RETENTION_POLICY_SOURCE:
        raise ValueError('Incorrect retention policy source')
    if brief.recommended_action != expected_retention_action(facts):
        raise ValueError('Recommendation violates retention policy')
    return True


def generate_validated_brief(facts, chunks):
    parser = PydanticOutputParser(pydantic_object=RetentionBrief)
    messages = build_retention_messages(facts, chunks)
    original = messages[1]['content']
    errors = []
    for attempt in range(1, MAX_BRIEF_RETRIES + 2):
        raw = call_llm(messages, temperature=0.0, max_tokens=300)
        try:
            if not isinstance(json.loads(raw), dict):
                raise ValueError('Expected one JSON object')
            brief = parser.invoke(raw)
            validate_brief_consistency(brief, facts, chunks)
            return dict(status='valid', attempts=attempt, brief=json.loads(brief.model_dump_json()), validation_errors=errors)
        except (ValueError, OutputParserException) as error:
            errors.append(str(error))
            print(f"Validation failure for {facts['subscriber_id']} on attempt {attempt}: {error}")
            if attempt <= MAX_BRIEF_RETRIES:
                messages = messages + [
                    {'role': 'assistant', 'content': raw},
                    {'role': 'user', 'content': 'VALIDATION ERROR:\n' + str(error) + '\n\nCorrect the response. Return one JSON object only.\n\n' + original},
                ]
    return dict(status='manual_review', attempts=MAX_BRIEF_RETRIES + 1, brief=None, validation_errors=errors)


def build_brief(subscriber_id):
    facts = build_subscriber_facts(subscriber_id)
    query, chunks = retrieve_retention_context(facts)
    return dict(subscriber_id=str(subscriber_id), facts=facts, retrieval_query=query,
                retrieved_sources=[dict(source=c['source'], similarity=float(c['similarity'])) for c in chunks],
                **generate_validated_brief(facts, chunks))


def generate_all_retention_briefs():
    records = []
    mock_llm.reset()
    with patch.dict(os.environ, {'LLM_MODE': 'mock'}):
        for rank, subscriber_id in enumerate(load_priority_subscribers().subscriber_id, 1):
            record = build_brief(subscriber_id)
            records.append(record)
            print(f'\nRank {rank}: {subscriber_id}')
            print('Facts:', record['facts'])
            print('Status:', record['status'], 'Attempts:', record['attempts'])
            print('Brief:', record['brief'])
    valid = [r for r in records if r['status'] == 'valid']
    print('\nRETENTION BRIEF SUMMARY')
    print('Total subscribers:', len(records))
    print('Valid briefs:', len(valid))
    print('Manual review:', len(records)-len(valid))
    print('Risk bands:', dict(Counter(r['facts']['risk_band'] for r in records)))
    print('Recommendations:', dict(Counter(r['brief']['recommended_action'] for r in valid)))
    print('Policy sources:', dict(Counter(r['brief']['policy_source'] for r in valid)))
    print('Attempts:', dict(Counter(r['attempts'] for r in records)))
    return records


def save_retention_briefs(records):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with RETENTION_BRIEFS_PATH.open('w', encoding='utf-8') as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n')
    saved = [json.loads(line) for line in RETENTION_BRIEFS_PATH.read_text(encoding='utf-8').splitlines() if line.strip()]
    assert len(saved) == 15
    assert [r['subscriber_id'] for r in saved] == load_priority_subscribers().subscriber_id.tolist()
    for r in saved:
        facts = r['facts']
        assert r['subscriber_id'] == facts['subscriber_id']
        assert facts['probability_matches_4dp']
        assert round(facts['churn_probability'], 4) == round(facts['stored_churn_probability'], 4)
        assert type(facts['tenure_months']) is int
        assert type(facts['failed_recharges_6m']) is int
        assert len(r['retrieved_sources']) == 3
        assert 1 <= r['attempts'] <= 3
        assert r['status'] == 'valid', f"Manual review required: {r['subscriber_id']}"
        validate_brief_consistency(RetentionBrief.model_validate(r['brief']), facts, r['retrieved_sources'])
    print('Output file:', RETENTION_BRIEFS_PATH)
    print('JSONL records:', len(saved))
    print('RETENTION BRIEF JSONL VALIDATION: PASS')
    return saved


def main():
    demonstrate_risk_boundaries()
    demonstrate_feature_reconstruction()
    verify_all_priority_subscribers()
    demonstrate_retention_prompt()
    records = generate_all_retention_briefs()
    save_retention_briefs(records)
    print('D5 RETENTION COPILOT IMPLEMENTATION: PASS')


if __name__ == '__main__':
    main()
