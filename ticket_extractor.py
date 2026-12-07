import json
import os
import pandas as pd
from typing import Optional, Literal
from pydantic import (BaseModel, Field, ValidationError)
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.exceptions import OutputParserException
import mock_llm
from llm_client import call_llm


class TicketRecord(BaseModel):

    subscriber_id: Optional[str] = None

    category: Literal[
        "billing",
        "signal",
        "plan_change",
        "cancellation",
        "other"
    ]

    urgency: int = Field(ge=1, le=5)

    wants_refund: bool



print("\nExample 1")

record = TicketRecord(
    subscriber_id="TP001",
    category="billing",
    urgency="3",
    wants_refund=False
)

print(type(record.urgency))
print(record)

print("\nExample 2")

try:

    TicketRecord(
        subscriber_id="TP001",
        category="billing",
        urgency=9,
        wants_refund=False
    )

except ValidationError as e:

    print(e.errors())


print("\nExample 3")

try:

    TicketRecord(
        subscriber_id="TP001",
        category="refund",
        urgency=2,
        wants_refund=True
    )

except ValidationError as e:

    print(e.errors())


parser = PydanticOutputParser(
    pydantic_object=TicketRecord
)

def llm_function(prompt_value):

    messages = []

    role_map = {
        "system": "system",
        "human": "user",
        "ai": "assistant"
    }

    for msg in prompt_value.to_messages():

        messages.append(
            {
                "role": role_map[msg.type],
                "content": msg.content
            }
        )

    return call_llm(messages)


prompt = (
    ChatPromptTemplate
    .from_messages(
        [
            (
                "system",
                "TICKET EXTRACTOR"
            ),
            (
                "human",
                "{ticket}"
            )
        ]
    )
    .partial(
        format_instructions=
        parser.get_format_instructions()
    )
)


tickets = pd.read_csv("data//raw//tickets.csv")

os.makedirs("outputs", exist_ok=True)

mock_llm.reset()

results = []


for _, row in tickets.iterrows():

    ticket_id = row["ticket_id"]
    ticket_text = row["text"]
    status = "manual_review"
    attempts = 0

    parsed_record = None

    messages_history = []
    response_text = ""
    for attempt in range(3):

        attempts += 1

        try:

            if attempt == 0:

                current_prompt = prompt.invoke(
                    {
                        "ticket":
                        ticket_text
                    }
                )

            else:

                current_prompt = (
                    ChatPromptTemplate
                    .from_messages(
                        messages_history
                    )
                    .invoke({})
                )

            response_text = call_llm(
    [
        {
            "role": "system",
            "content": "TICKET EXTRACTOR"
        },
        {
            "role": "user",
            "content": ticket_text
        },
        {
            "role": "assistant",
            "content": response_text
        },
        {
            "role": "user",
            "content":
            f"VALIDATION ERROR: {str()}"
        }
    ]
)

            parsed_record = parser.parse(
                response_text
            )

            status = "valid"

            break

        except OutputParserException as e:

            if attempt == 2:
                break
            messages_history.extend(
                [
                    (
                        "system",
                        "TICKET EXTRACTOR"
                    ),
                    (
                        "human",
                        ticket_text
                    ),
                    (
                        "ai",
                        response_text
                    ),
                    (
                        "human",
                        f"VALIDATION ERROR: {str()}"
                    )
                ]
            )

    results.append(
        {
            "ticket_id":
                ticket_id,

            "status":
                status,

            "attempts":
                attempts,

            "record":
                (
                    json.loads(
                        parsed_record
                        .model_dump_json()
                    )
                    if parsed_record
                    else None
                )
        }
    )



with open(
    "outputs//ticket_extractions.jsonl",
    "w",
    encoding="utf-8"
) as f:

    for row in results:

        f.write(
            json.dumps(row)
            + "\n"
        )

print(
    "Saved outputs//"
    "ticket_extractions.jsonl"
)


summary = pd.DataFrame(results)

print(summary["status"].value_counts())