
"""Compare weak, zero-shot and few-shot ticket classification."""

import os
from unittest.mock import patch

import pandas as pd

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

import mock_llm

from src.config import RAW_DIR, OUTPUT_DIR
from src.llm_client import call_llm


VALID_LABELS = [
    "billing",
    "signal",
    "plan_change",
    "cancellation",
]


WEAK_SYSTEM_PROMPT = (
    "TICKET CLASSIFIER. Classify the ticket."
)


STRONG_SYSTEM_PROMPT = (
    "TICKET CLASSIFIER.\n"
    "You are a Tata Play customer support ticket classifier.\n"
    "Classify the customer's ticket into exactly one of "
    "the following four categories:\n"
    "billing: recharge, payment, charges or refund issues.\n"
    "signal: signal, picture, channels or technical issues.\n"
    "plan_change: changes to subscription plans or packs.\n"
    "cancellation: closing or stopping the subscription.\n"
    "Respond with only the label.\n"
    "Do not create new labels.\n"
    "Do not include explanations or additional text."
)


def load_classification_data():
    """Load readable tickets and the supplied few-shot examples."""

    tickets = pd.read_csv(
        RAW_DIR / "tickets.csv"
    )

    examples = pd.read_csv(
        RAW_DIR / "few_shot_examples.csv"
    )

    unreadable_mask = (
        tickets["text"].str.strip() == "..."
    )

    unreadable = tickets.loc[
        unreadable_mask
    ].copy()

    readable = tickets.loc[
        ~unreadable_mask
    ].copy().reset_index(drop=True)

    print("\nDATASET VALIDATION")
    print("-" * 70)

    print("Total tickets:", len(tickets))
    print("Unreadable tickets:", len(unreadable))
    print("Readable tickets:", len(readable))
    print("Few-shot examples:", len(examples))

    print("\nExcluded unreadable tickets:")

    print(
        unreadable[
            ["ticket_id", "text", "true_category"]
        ].to_string(index=False)
    )

    print("\nReadable ticket category distribution:")

    print(
        readable["true_category"]
        .value_counts()
        .to_string()
    )

    print("\nFew-shot example distribution:")

    print(
        examples["label"]
        .value_counts()
        .to_string()
    )

    assert len(tickets) == 150
    assert len(unreadable) == 4
    assert len(readable) == 146
    assert len(examples) == 13

    assert readable["ticket_id"].is_unique

    assert readable[
        "true_category"
    ].isin(VALID_LABELS).all()

    assert examples[
        "label"
    ].isin(VALID_LABELS).all()

    print("\nDataset validation: PASS")

    return readable, examples


def build_few_shot_prompt(examples):
    """Append all supplied examples in the mock's required format."""

    formatted_examples = []

    for row in examples.itertuples(index=False):

        formatted_examples.append(
            f"Ticket: {row.text}\n"
            f"Label: {row.label}"
        )

    examples_text = "\n\n".join(
        formatted_examples
    )

    return (
        STRONG_SYSTEM_PROMPT
        + "\n\nExamples:\n"
        + examples_text
    )


def llm_adapter(prompt_value):
    """Convert LangChain messages into chat API messages."""

    role_mapping = {
        "system": "system",
        "human": "user",
        "ai": "assistant",
    }

    messages = []

    for message in prompt_value.to_messages():

        messages.append(
            {
                "role": role_mapping[message.type],
                "content": message.content,
            }
        )

    return call_llm(
        messages,
        temperature=0.0,
        max_tokens=300,
    )


def build_classification_chain(system_prompt):
    """Construct a LangChain prompt-to-text classification chain."""

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_prompt),
            ("human", "{ticket_text}"),
        ]
    )

    chain = (
        prompt
        | llm_adapter
        | StrOutputParser()
    )

    return chain


def run_experiment(name, system_prompt, tickets):
    """Classify readable tickets and measure actual API statistics."""

    print("\n" + "=" * 70)
    print(f"EXPERIMENT: {name}")
    print("=" * 70)

    mock_llm.reset()

    chain = build_classification_chain(
        system_prompt
    )

    original_post = mock_llm.post

    statistics = {
        "post_calls": 0,
        "rate_limited": 0,
        "successful_responses": 0,
    }

    def tracked_post(*args, **kwargs):
        """Track actual POST calls and HTTP response statuses."""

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

    predictions = []

    with patch.object(
        mock_llm,
        "post",
        side_effect=tracked_post,
    ):

        for index, row in enumerate(
            tickets.itertuples(index=False),
            start=1,
        ):

            prediction = chain.invoke(
                {
                    "ticket_text": row.text,
                }
            )

            predictions.append(prediction)

            if index % 25 == 0 or index == len(tickets):

                print(
                    f"Processed {index}/{len(tickets)} tickets"
                )

    prediction_series = pd.Series(
        predictions,
        index=tickets.index,
        dtype="str",
    )

    valid_count = int(
        prediction_series.isin(
            VALID_LABELS
        ).sum()
    )

    correct_count = int(
        (
            prediction_series
            == tickets["true_category"]
        ).sum()
    )

    accuracy = correct_count / len(tickets)

    assert len(predictions) == len(tickets)

    assert (
        statistics["successful_responses"]
        == len(tickets)
    )

    metrics = {
        "Prompt": name,
        "Tickets": len(tickets),
        "Valid Labels": valid_count,
        "Invalid Labels": len(tickets) - valid_count,
        "Correct": correct_count,
        "Incorrect": len(tickets) - correct_count,
        "Accuracy (%)": accuracy * 100,
        "Recovered 429": statistics["rate_limited"],
        "POST Calls": statistics["post_calls"],
    }

    print("\nEXPERIMENT RESULTS")

    for key, value in metrics.items():

        if isinstance(value, float):

            print(f"{key}: {value:.4f}")

        else:

            print(f"{key}: {value}")

    print("\nFirst five predictions:")

    preview = tickets[
        ["ticket_id", "true_category"]
    ].head(5).copy()

    preview["prediction"] = predictions[:5]

    print(preview.to_string(index=False))

    return predictions, metrics


def print_confusion_matrix(tickets, predictions, name):
    """Print a confusion matrix for a valid-label experiment."""

    actual = pd.Categorical(
        tickets["true_category"],
        categories=VALID_LABELS,
    )

    predicted = pd.Categorical(
        predictions,
        categories=VALID_LABELS,
    )

    matrix = pd.crosstab(
        actual,
        predicted,
        rownames=["Actual"],
        colnames=["Predicted"],
        dropna=False,
    )

    print(f"\n{name.upper()} CONFUSION MATRIX")

    print(matrix.to_string())


def analyse_few_shot_errors(tickets, predictions):
    """Display all tickets incorrectly classified by few-shot prompting."""

    analysis = tickets[
        ["ticket_id", "text", "true_category"]
    ].copy()

    analysis["few_shot"] = predictions

    errors = analysis.loc[
        analysis["true_category"]
        != analysis["few_shot"]
    ].copy()

    print("\n" + "=" * 70)
    print("FEW-SHOT ERROR ANALYSIS")
    print("=" * 70)

    print("Incorrect predictions:", len(errors))

    for row in errors.itertuples(index=False):

        print("\nTicket ID:", row.ticket_id)
        print("Ticket text:", row.text)
        print("True category:", row.true_category)
        print("Predicted category:", row.few_shot)

    return errors


def save_classification_results(
    tickets,
    zero_shot_predictions,
    few_shot_predictions,
):
    """Save and validate the required classification CSV."""

    results = tickets[
        ["ticket_id", "true_category"]
    ].copy()

    results["zero_shot"] = zero_shot_predictions

    results["few_shot"] = few_shot_predictions

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        OUTPUT_DIR / "ticket_classification.csv"
    )

    results.to_csv(
        output_path,
        index=False,
    )

    saved = pd.read_csv(output_path)

    expected_columns = [
        "ticket_id",
        "true_category",
        "zero_shot",
        "few_shot",
    ]

    assert saved.shape == (146, 4)

    assert saved.columns.tolist() == expected_columns

    assert saved["ticket_id"].is_unique

    assert saved.isna().sum().sum() == 0

    assert saved["zero_shot"].isin(
        VALID_LABELS
    ).all()

    assert saved["few_shot"].isin(
        VALID_LABELS
    ).all()

    assert (
        saved["ticket_id"].tolist()
        == tickets["ticket_id"].tolist()
    )

    print("\nOUTPUT FILE VALIDATION")
    print("-" * 70)

    print("Output path:", output_path)
    print("Shape:", saved.shape)
    print("Columns:", saved.columns.tolist())
    print("Unique ticket IDs:", saved["ticket_id"].nunique())
    print("Missing values:", saved.isna().sum().sum())
    print("File size:", output_path.stat().st_size, "bytes")

    print("\nFirst 10 saved rows:")

    print(
        saved.head(10).to_string(index=False)
    )

    print("\nOutput validation: PASS")

    return saved


def verify_reference_results(metrics, errors):
    """Compare measured results against the assignment references."""

    expected = {
        "Weak": {
            "Valid Labels": 0,
            "Correct": 0,
        },
        "Zero-shot": {
            "Valid Labels": 146,
            "Correct": 123,
        },
        "Few-shot": {
            "Valid Labels": 146,
            "Correct": 142,
        },
    }

    for result in metrics:

        reference = expected[
            result["Prompt"]
        ]

        assert (
            result["Valid Labels"]
            == reference["Valid Labels"]
        ), f"{result['Prompt']}: valid-label count mismatch"

        assert (
            result["Correct"]
            == reference["Correct"]
        ), f"{result['Prompt']}: correct prediction count mismatch"

        assert result["Recovered 429"] == 18

        assert result["POST Calls"] == 164

    assert len(errors) == 4

    print("\nAll reference result checks: PASS")


def main():
    """Run all three offline classification experiments."""

    print("=" * 70)
    print("PART D2 - PROMPT DESIGN AND FEW-SHOT CLASSIFICATION")
    print("=" * 70)

    tickets, examples = load_classification_data()

    few_shot_prompt = build_few_shot_prompt(
        examples
    )

    print("\nWEAK SYSTEM PROMPT")
    print(WEAK_SYSTEM_PROMPT)

    print("\nSTRONG ZERO-SHOT SYSTEM PROMPT")
    print(STRONG_SYSTEM_PROMPT)

    print("\nFEW-SHOT SYSTEM PROMPT")
    print(few_shot_prompt)

    experiments = [
        ("Weak", WEAK_SYSTEM_PROMPT),
        ("Zero-shot", STRONG_SYSTEM_PROMPT),
        ("Few-shot", few_shot_prompt),
    ]

    predictions = {}
    all_metrics = []

    with patch.dict(
        os.environ,
        {"LLM_MODE": "mock"},
    ):

        for name, system_prompt in experiments:

            result, metrics = run_experiment(
                name,
                system_prompt,
                tickets,
            )

            predictions[name] = result

            all_metrics.append(metrics)

    summary = pd.DataFrame(all_metrics)

    print("\n" + "=" * 70)
    print("FINAL CLASSIFICATION COMPARISON")
    print("=" * 70)

    print(
        summary.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    zero_accuracy = all_metrics[1]["Accuracy (%)"]

    few_accuracy = all_metrics[2]["Accuracy (%)"]

    print(
        "\nFew-shot accuracy improvement:",
        f"{few_accuracy - zero_accuracy:.4f}",
        "percentage points",
    )

    print_confusion_matrix(
        tickets,
        predictions["Zero-shot"],
        "Zero-shot",
    )

    print_confusion_matrix(
        tickets,
        predictions["Few-shot"],
        "Few-shot",
    )

    errors = analyse_few_shot_errors(
        tickets,
        predictions["Few-shot"],
    )

    save_classification_results(
        tickets,
        predictions["Zero-shot"],
        predictions["Few-shot"],
    )

    verify_reference_results(
        all_metrics,
        errors,
    )

    print("\n" + "=" * 70)
    print("PART D2 CLASSIFICATION ACCEPTANCE: PASS")
    print("=" * 70)


if __name__ == "__main__":
    main()

