import os
import pandas as pd
import chromadb

from chromadb.utils import embedding_functions

from llm_client import call_llm


def chunk_text(text, size=400, overlap=60):
    """
    Chunk text using fixed-size overlapping windows.
    """

    chunks = []

    step = size - overlap

    start = 0

    while start + overlap < len(text):

        chunk = text[start:start + size]

        chunks.append(chunk)

        start += step

    return chunks


client = chromadb.Client()

embedding_fn = (embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2"
    )
)

collection = client.create_collection(name="policies",
    metadata={
        "hnsw:space": "cosine"
    },
    embedding_function=embedding_fn
)


policy_folder = "data//policies"

chunk_counter = 0

for filename in os.listdir(policy_folder):

    filepath = os.path.join(
        policy_folder,
        filename
    )

    with open(filepath, "r", encoding="utf-8") as f:

        text = f.read()

    chunks = chunk_text(text)

    for index, chunk in enumerate(chunks):

        chunk_id = f"chunk_{chunk_counter}"

        collection.add(
            ids=[chunk_id],
            documents=[chunk],
            metadatas=[
                {
                    "source": filename,
                    "chunk": index
                }
            ]
        )

        chunk_counter += 1

print(
    "Total chunks:",
    chunk_counter
)


def retrieve(query, k=3):
    """
    Retrieve top-k chunks.
    """

    results = collection.query( query_texts=[query], n_results=k)

    output = []

    for i in range(len(results["documents"][0])):

        distance = (results["distances"][0][i]        )

        similarity = (1 - distance)

        output.append({
            "source":
                results["metadatas"][0][i]["source"],
            "similarity":
                similarity,
            "text":
                results["documents"][0][i]
        })

    return output


SIMILARITY_THRESHOLD = 0.32


def answer(question):
    """
    RAG answer with threshold.
    """

    retrieved = retrieve(
        question,
        k=3
    )

    best_similarity = (
        retrieved[0]["similarity"]
    )

    if best_similarity < SIMILARITY_THRESHOLD:

        return {
            "answer":
                "I don't have enough information to answer that.",
            "sources": []
        }

    context = []

    for item in retrieved:

        context.append(
            f"[{item['source']}]\n"
            f"{item['text']}"
        )

    context_text = (
        "\n\n".join(context)
    )

    messages = [
        {
            "role": "system",
            "content":
            (
                "POLICY ASSISTANT\n\n"
                "Answer using ONLY the "
                "context below."
            )
        },
        {
            "role": "user",
            "content":
            (
                f"CONTEXT:\n"
                f"{context_text}\n\n"
                f"QUESTION:\n"
                f"{question}"
            )
        }
    ]

    response = call_llm(messages)

    return {
        "answer":
            response,
        "sources":
            [
                x["source"]
                for x in retrieved
            ]
    }


eval_df = pd.read_csv(
    "data//raw//policy_eval.csv"
)

results = []

for _, row in eval_df.iterrows():

    question = row["question"]

    retrieval = retrieve(
        question,
        k=3
    )

    top1_source = retrieval[0]["source"]

    top1_similarity = (
        retrieval[0]["similarity"]
    )

    expected_file = row["expected_file"]

    hit_at_3 = any(
        r["source"] == expected_file
        for r in retrieval
    )

    grounded = answer(question)

    ungrounded = call_llm(
        [
            {
                "role": "system",
                "content":
                "POLICY ASSISTANT. "
                "Answer the question."
            },
            {
                "role": "user",
                "content":
                question
            }
        ]
    )

    results.append(
        {
            "question":
                question,
            "expected_file":
                expected_file,
            "top1_source":
                top1_source,
            "top1_similarity":
                top1_similarity,
            "hit_at_3":
                hit_at_3,
            "grounded_answer":
                grounded["answer"],
            "ungrounded_answer":
                ungrounded
        }
    )


os.makedirs(
    "outputs",
    exist_ok=True
)

pd.DataFrame(results).to_csv(
    "outputs//rag_eval.csv",
    index=False
)

print(
    "Saved outputs//rag_eval.csv"
)