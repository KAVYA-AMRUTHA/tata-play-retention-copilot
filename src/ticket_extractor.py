
"""Validated structured extraction of support tickets."""

from typing import Optional, Literal

from pydantic import (
    BaseModel,
    Field,
    ValidationError,
)

import os
import json

from collections import Counter
from unittest.mock import patch

import pandas as pd

from langchain_core.prompts import (
    ChatPromptTemplate,
    MessagesPlaceholder,
)

from langchain_core.messages import (
    AIMessage,
    HumanMessage,
)

from langchain_core.output_parsers import (
    PydanticOutputParser,
)

from langchain_core.exceptions import (
    OutputParserException,
)

import mock_llm

from src.config import RAW_DIR, OUTPUT_DIR
from src.ticket_classifier import llm_adapter


class TicketRecord(BaseModel):
    """Validated structured information from a support ticket."""

    subscriber_id: Optional[str] = None

    category: Literal[
        "billing",
        "signal",
        "plan_change",
        "cancellation",
        "other",
    ]

    urgency: int = Field(
        ge=1,
        le=5,
    )

    wants_refund: bool


def demonstrate_pydantic_validation():
    """Demonstrate type coercion and schema validation."""

    print("=" * 70)
    print("PART D3 - PYDANTIC VALIDATION DEMONSTRATIONS")
    print("=" * 70)

    base_record = {
        "subscriber_id": "TP00001",
        "category": "billing",
        "urgency": 3,
        "wants_refund": True,
    }

    # Case 1: Type coercion

    print("\nCASE 1: STRING TO INTEGER CONVERSION")
    print("-" * 70)

    input_data = {
        **base_record,
        "urgency": "3",
    }

    record = TicketRecord.model_validate(
        input_data
    )

    print("Input urgency:", repr(input_data["urgency"]))

    print(
        "Input type:",
        type(input_data["urgency"]).__name__,
    )

    print("Validated urgency:", record.urgency)

    print(
        "Validated type:",
        type(record.urgency).__name__,
    )

    print("Validated JSON:", record.model_dump_json())

    assert record.urgency == 3

    assert isinstance(record.urgency, int)

    print("Case 1: PASS")

    # Case 2: Invalid urgency

    print("\nCASE 2: INVALID URGENCY")
    print("-" * 70)

    input_data = {
        **base_record,
        "urgency": 9,
    }

    print("Input urgency:", input_data["urgency"])

    try:

        TicketRecord.model_validate(input_data)

    except ValidationError as error:

        print("Exception:", type(error).__name__)

        for item in error.errors():

            print("Field:", item["loc"][0])
            print("Error type:", item["type"])
            print("Message:", item["msg"])

        assert error.errors()[0]["loc"] == (
            "urgency",
        )

        assert (
            error.errors()[0]["type"]
            == "less_than_equal"
        )

        print("Case 2: PASS")

    else:

        raise AssertionError(
            "Invalid urgency was accepted."
        )

    # Case 3: Invalid category

    print("\nCASE 3: INVALID CATEGORY")
    print("-" * 70)

    input_data = {
        **base_record,
        "category": "refund",
    }

    print("Input category:", input_data["category"])

    try:

        TicketRecord.model_validate(input_data)

    except ValidationError as error:

        print("Exception:", type(error).__name__)

        for item in error.errors():

            print("Field:", item["loc"][0])
            print("Error type:", item["type"])
            print("Message:", item["msg"])

        assert error.errors()[0]["loc"] == (
            "category",
        )

        assert (
            error.errors()[0]["type"]
            == "literal_error"
        )

        print("Case 3: PASS")

    else:

        raise AssertionError(
            "Invalid category was accepted."
        )

    print("\n" + "=" * 70)
    print("ALL THREE PYDANTIC DEMONSTRATIONS: PASS")
    print("=" * 70)


MAX_VALIDATION_RETRIES = 2

EXTRACTOR_SYSTEM_PROMPT = (
    "TICKET EXTRACTOR.\n"
    "You are a Tata Play customer support information "
    "extraction assistant.\n"
    "Extract structured information from the ticket.\n"
    "Use null when the subscriber ID is not explicitly "
    "mentioned in the ticket text.\n"
    "Classify the category using the allowed values.\n"
    "Assign urgency between 1 and 5.\n"
    "Set wants_refund to true only when the customer "
    "requests a refund.\n"
    "Return only the required JSON object.\n\n"
    "{format_instructions}"
)


def build_extraction_chain():
    """Build the extraction prompt, LLM adapter and parser."""

    parser = PydanticOutputParser(
        pydantic_object=TicketRecord
    )

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", EXTRACTOR_SYSTEM_PROMPT),
            ("human", "{ticket_text}"),
            MessagesPlaceholder(
                variable_name="retry_history"
            ),
        ]
    )

    prompt = prompt.partial(
        format_instructions=(
            parser.get_format_instructions()
        )
    )

    def capture_and_parse(raw_reply):
        """Parse the reply and preserve it if validation fails."""

        try:

            return parser.invoke(raw_reply)

        except OutputParserException as error:

            error.llm_output = raw_reply

            raise

    chain = (
        prompt
        | llm_adapter
        | capture_and_parse
    )

    return chain


def identify_failure(raw_reply, ticket_text):
    """Identify the first-attempt JSON or schema failure."""

    try:

        parsed = json.loads(raw_reply)

    except json.JSONDecodeError:

        if ticket_text.strip() == "...":

            return "unreadable_ticket"

        return "json_wrapped_in_prose"

    try:

        TicketRecord.model_validate(parsed)

    except ValidationError as error:

        for item in error.errors():

            field = item["loc"][0]

            if field == "urgency":

                return "invalid_urgency"

            if field == "category":

                return "invalid_category"

        return "other_schema_error"

    return "other_parser_error"


def extract_ticket(
    ticket_id,
    ticket_text,
    chain,
    failure_counts,
):
    """Extract one ticket with up to two validation retries."""

    retry_history = []

    max_attempts = MAX_VALIDATION_RETRIES + 1

    for attempt in range(1, max_attempts + 1):

        try:

            record = chain.invoke(
                {
                    "ticket_text": ticket_text,
                    "retry_history": retry_history,
                }
            )

            return {
                "ticket_id": ticket_id,
                "status": "valid",
                "attempts": attempt,
                "record": json.loads(
                    record.model_dump_json()
                ),
            }

        except OutputParserException as error:

            raw_reply = error.llm_output

            if raw_reply is None:

                raw_reply = ""

            if attempt == 1:

                failure_type = identify_failure(
                    raw_reply,
                    ticket_text,
                )

                failure_counts[failure_type] += 1

                print(
                    f"{ticket_id}: First-attempt failure "
                    f"- {failure_type}"
                )

            if attempt < max_attempts:

                retry_history.append(
                    AIMessage(
                        content=raw_reply
                    )
                )

                retry_history.append(
                    HumanMessage(
                        content=(
                            "VALIDATION ERROR:\n"
                            + str(error)
                        )
                    )
                )

            else:

                print(
                    f"{ticket_id}: "
                    "MANUAL REVIEW after 3 attempts"
                )

    return {
        "ticket_id": ticket_id,
        "status": "manual_review",
        "attempts": max_attempts,
        "record": None,
    }


def run_extraction():
    """Process all 150 tickets and track API activity."""

    tickets = pd.read_csv(
        RAW_DIR / "tickets.csv"
    )

    assert len(tickets) == 150

    assert tickets["ticket_id"].is_unique

    chain = build_extraction_chain()

    failure_counts = Counter()

    statistics = {
        "post_calls": 0,
        "rate_limited": 0,
        "successful_responses": 0,
    }

    mock_llm.reset()

    original_post = mock_llm.post

    def tracked_post(*args, **kwargs):
        """Count actual HTTP requests and response statuses."""

        statistics["post_calls"] += 1

        response = original_post(
            *args,
            **kwargs,
        )

        if response.status_code == 429:

            statistics["rate_limited"] += 1

        elif response.status_code == 200:

            statistics["successful_responses"] += 1

        return response

    results = []

    print("\n" + "=" * 70)
    print("STRUCTURED TICKET EXTRACTION")
    print("=" * 70)

    with patch.dict(
        os.environ,
        {"LLM_MODE": "mock"},
    ):

        with patch.object(
            mock_llm,
            "post",
            side_effect=tracked_post,
        ):

            for index, row in enumerate(
                tickets.itertuples(index=False),
                start=1,
            ):

                result = extract_ticket(
                    ticket_id=row.ticket_id,
                    ticket_text=row.text,
                    chain=chain,
                    failure_counts=failure_counts,
                )

                results.append(result)

                if index % 25 == 0 or index == len(tickets):

                    print(
                        f"Processed {index}/{len(tickets)} tickets"
                    )

    return (
        tickets,
        results,
        failure_counts,
        statistics,
    )


def summarise_results(
    results,
    failure_counts,
    statistics,
):
    """Calculate extraction outcomes and failure statistics."""

    valid_records = [
        item
        for item in results
        if item["status"] == "valid"
    ]

    manual_review = [
        item
        for item in results
        if item["status"] == "manual_review"
    ]

    valid_first_attempt = sum(
        item["attempts"] == 1
        for item in valid_records
    )

    valid_after_one_retry = sum(
        item["attempts"] == 2
        for item in valid_records
    )

    valid_after_two_retries = sum(
        item["attempts"] == 3
        for item in valid_records
    )

    refund_count = sum(
        item["record"]["wants_refund"] is True
        for item in valid_records
    )

    null_id_count = sum(
        item["record"]["subscriber_id"] is None
        for item in valid_records
    )

    invalid_json = (
        failure_counts["json_wrapped_in_prose"]
        + failure_counts["unreadable_ticket"]
    )

    invalid_schema = (
        failure_counts["invalid_urgency"]
        + failure_counts["invalid_category"]
        + failure_counts["other_schema_error"]
    )

    metrics = {
        "Total tickets": len(results),
        "Valid on first attempt": valid_first_attempt,
        "Valid after one retry": valid_after_one_retry,
        "Valid after two retries": valid_after_two_retries,
        "Total valid records": len(valid_records),
        "Manual review": len(manual_review),
        "First-attempt failures": sum(
            failure_counts.values()
        ),
        "Invalid JSON": invalid_json,
        "JSON wrapped in prose": failure_counts[
            "json_wrapped_in_prose"
        ],
        "Unreadable tickets": failure_counts[
            "unreadable_ticket"
        ],
        "Invalid schema": invalid_schema,
        "Invalid urgency": failure_counts[
            "invalid_urgency"
        ],
        "Invalid category": failure_counts[
            "invalid_category"
        ],
        "Refund requests": refund_count,
        "Null subscriber IDs": null_id_count,
        "Recovered HTTP 429": statistics[
            "rate_limited"
        ],
        "Successful HTTP responses": statistics[
            "successful_responses"
        ],
        "Total POST calls": statistics[
            "post_calls"
        ],
        "Total extraction attempts": sum(
            item["attempts"]
            for item in results
        ),
    }

    print("\n" + "=" * 70)
    print("FINAL EXTRACTION SUMMARY")
    print("=" * 70)

    for key, value in metrics.items():

        print(f"{key}: {value}")

    print(
        "\nFirst-attempt success rate:",
        f"{valid_first_attempt / len(results) * 100:.4f}%",
    )

    print(
        "Final extraction success rate:",
        f"{len(valid_records) / len(results) * 100:.4f}%",
    )

    print("\nManual review records:")

    for item in manual_review:

        print(
            json.dumps(
                item,
                ensure_ascii=False,
            )
        )

    print("\nValidated category distribution:")

    category_counts = Counter(
        item["record"]["category"]
        for item in valid_records
    )

    for category, count in category_counts.items():

        print(f"{category}: {count}")

    print("\nValidated urgency distribution:")

    urgency_counts = Counter(
        item["record"]["urgency"]
        for item in valid_records
    )

    for urgency, count in sorted(
        urgency_counts.items()
    ):

        print(f"Urgency {urgency}: {count}")

    return metrics


def save_extraction_results(tickets, results):
    """Write and validate the required JSONL output."""

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        OUTPUT_DIR / "ticket_extractions.jsonl"
    )

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        for item in results:

            file.write(
                json.dumps(
                    item,
                    ensure_ascii=False,
                )
                + "\n"
            )

    with output_path.open(
        "r",
        encoding="utf-8",
    ) as file:

        saved = [
            json.loads(line)
            for line in file
        ]

    assert len(saved) == 150

    saved_ids = [
        item["ticket_id"]
        for item in saved
    ]

    assert len(set(saved_ids)) == 150

    assert saved_ids == tickets["ticket_id"].tolist()

    for item in saved:

        assert set(item.keys()) == {
            "ticket_id",
            "status",
            "attempts",
            "record",
        }

        assert 1 <= item["attempts"] <= 3

        if item["status"] == "valid":

            TicketRecord.model_validate(
                item["record"]
            )

        elif item["status"] == "manual_review":

            assert item["record"] is None

            assert item["attempts"] == 3

        else:

            raise AssertionError(
                f"Unexpected status: {item['status']}"
            )

    expected_manual_ids = set(
        tickets.loc[
            tickets["text"].str.strip() == "...",
            "ticket_id",
        ]
    )

    actual_manual_ids = {
        item["ticket_id"]
        for item in saved
        if item["status"] == "manual_review"
    }

    assert actual_manual_ids == expected_manual_ids

    print("\n" + "=" * 70)
    print("JSONL OUTPUT VALIDATION")
    print("=" * 70)

    print("Output path:", output_path)

    print("Total JSONL records:", len(saved))

    print("Unique ticket IDs:", len(set(saved_ids)))

    print("Original ticket order preserved: True")

    print("All valid records passed schema validation")

    print("Manual review IDs:", sorted(actual_manual_ids))

    print(
        "File size:",
        output_path.stat().st_size,
        "bytes",
    )

    print("\nFirst five JSONL records:")

    for item in saved[:5]:

        print(
            json.dumps(
                item,
                ensure_ascii=False,
            )
        )

    print("\nOutput validation: PASS")


def verify_reference_results(metrics):
    """Compare measured extraction results with reference counts."""

    expected = {
        "Total tickets": 150,
        "Valid on first attempt": 118,
        "Valid after one retry": 28,
        "Valid after two retries": 0,
        "Total valid records": 146,
        "Manual review": 4,
        "First-attempt failures": 32,
        "Invalid JSON": 16,
        "JSON wrapped in prose": 12,
        "Unreadable tickets": 4,
        "Invalid schema": 16,
        "Invalid urgency": 6,
        "Invalid category": 10,
        "Refund requests": 31,
        "Null subscriber IDs": 75,
        "Recovered HTTP 429": 23,
        "Successful HTTP responses": 186,
        "Total POST calls": 209,
        "Total extraction attempts": 186,
    }

    print("\n" + "=" * 70)
    print("REFERENCE RESULT VERIFICATION")
    print("=" * 70)

    mismatches = []

    for key, expected_value in expected.items():

        actual_value = metrics[key]

        passed = actual_value == expected_value

        status = "PASS" if passed else "FAIL"

        print(
            f"{key}: expected={expected_value}, "
            f"actual={actual_value} - {status}"
        )

        if not passed:

            mismatches.append(key)

    assert not mismatches, (
        f"Reference mismatches: {mismatches}"
    )

    print("\nAll reference result checks: PASS")


def main():
    """Execute demonstrations and the full extraction pipeline."""

    demonstrate_pydantic_validation()

    (
        tickets,
        results,
        failure_counts,
        statistics,
    ) = run_extraction()

    metrics = summarise_results(
        results,
        failure_counts,
        statistics,
    )

    save_extraction_results(
        tickets,
        results,
    )

    verify_reference_results(metrics)

    print("\n" + "=" * 70)
    print("PART D3 STRUCTURED EXTRACTION ACCEPTANCE: PASS")
    print("=" * 70)


if __name__ == "__main__":
    main()

