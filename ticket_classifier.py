import pandas as pd
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
import mock_llm
from llm_client import (call_llm, RECOVERED_RATE_LIMITS)


VALID_LABELS = {"billing", "signal", "plan_change", "cancellation"}


def llm_function(prompt_value):
    """
    Execute llm call from a LangChain prompt.
    """

    messages = []

    for msg in prompt_value.to_messages():

        role_map = {
            "system": "system",
            "human": "user",
            "ai": "assistant"
        }

        messages.append(
            {
                "role": role_map[msg.type],
                "content": msg.content
            }
        )

    return call_llm(messages)


def run_prompt(prompt, tickets_df):
    """
    Run classification prompt
    against every ticket.
    """

    parser = StrOutputParser()

    chain = (
        prompt
        | llm_function
        | parser
    )

    predictions = []

    for _, row in tickets_df.iterrows():

        prediction = chain.invoke(
            {
                "ticket": row["text"]
            }
        )

        predictions.append(prediction.strip())

    return predictions


def accuracy(predictions, actual):
    """
    Simple accuracy.
    """

    correct = sum(
        p == a
        for p, a in zip(predictions, actual)
    )

    return correct / len(actual)


tickets = pd.read_csv("data//raw//tickets.csv")
print(tickets.columns.tolist())

examples = pd.read_csv("data//raw//few_shot_examples.csv")
print(examples.columns.tolist())
print(examples.head())

# remove unreadable tickets

tickets_clean = tickets[~tickets["text"].str.strip().eq("...")].copy()


weak_prompt = (ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "TICKET CLASSIFIER. "
                "Classify the ticket."
            ),
            (
                "human",
                "{ticket}"
            )
        ]
    )
)


zero_shot_prompt = (
    ChatPromptTemplate
    .from_messages(
        [
            (
                "system",
                """
TICKET CLASSIFIER

You are a ticket classifier.

Choose exactly one label:

billing
signal
plan_change
cancellation

Return only the label.

Do not explain.
Do not create new labels.
"""
            ),
            (
                "human",
                "{ticket}"
            )
        ]
    )
)


few_shot_messages = []

few_shot_messages.append(
    (
        "system",
        """
TICKET CLASSIFIER

You are a ticket classifier.

Choose exactly one label:

billing
signal
plan_change
cancellation

Return only the label.

Do not explain.
Do not create new labels.
"""
    )
)

for _, row in examples.iterrows():

    few_shot_messages.append(
        (
            "human",
            row["text"]
        )
    )

    few_shot_messages.append(
        (
            "ai",
            row["text"]
        )
    )

few_shot_messages.append(
    (
        "human",
        "{ticket}"
    )
)

few_shot_prompt = (ChatPromptTemplate.from_messages(few_shot_messages))


mock_llm.reset()

weak_predictions = run_prompt(weak_prompt, tickets_clean)

weak_valid = sum(
    p in VALID_LABELS
    for p in weak_predictions
)

weak_acc = accuracy(
    weak_predictions,
    tickets_clean["true_category"]
)

print("\nWEAK")
print("Valid Labels:", weak_valid)
print("Accuracy:", round(weak_acc, 4))
print(
    "Recovered Rate Limits:",
    RECOVERED_RATE_LIMITS
)


mock_llm.reset()

zero_predictions = run_prompt(
    zero_shot_prompt,
    tickets_clean
)

zero_valid = sum(
    p in VALID_LABELS
    for p in zero_predictions
)

zero_acc = accuracy(
    zero_predictions,
    tickets_clean["true_category"]
)

print("\nZERO SHOT")
print("Valid Labels:", zero_valid)
print("Accuracy:", round(zero_acc, 4))


mock_llm.reset()

few_predictions = run_prompt(
    few_shot_prompt,
    tickets_clean
)

few_valid = sum(
    p in VALID_LABELS
    for p in few_predictions
)

few_acc = accuracy(
    few_predictions,
    tickets_clean["true_category"]
)

print("\nFEW SHOT")
print("Valid Labels:", few_valid)
print("Accuracy:", round(few_acc, 4))


output = pd.DataFrame(
    {
        "ticket_id":
            tickets_clean["ticket_id"],
        "true_category":
            tickets_clean["true_category"],
        "zero_shot":
            zero_predictions,
        "few_shot":
            few_predictions
    }
)

output.to_csv(
    "outputs//ticket_classification.csv",
    index=False
)

print(
    "\nSaved outputs//ticket_classification.csv"
)


errors = output[
    output["few_shot"]
    != output["true_category"]
]

print("\nFew Shot Errors")

print(errors)