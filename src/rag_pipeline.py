
"""Retrieval-augmented policy assistant for Tata Play."""

from collections import Counter
from pathlib import Path

import chromadb

from chromadb.utils.embedding_functions import (
    SentenceTransformerEmbeddingFunction,
)

from src.config import DATA_DIR

from src.llm_client import call_llm
POLICY_DIR = DATA_DIR / "policies"

EMBEDDING_MODEL = "all-MiniLM-L6-v2"

CHUNK_SIZE = 400

CHUNK_OVERLAP = 60

TOP_K = 3
REJECTION_THRESHOLD = 0.318848

FALLBACK_ANSWER = (
    "I don't have enough information to answer that."
)

GROUNDED_SYSTEM_PROMPT = (
    "POLICY ASSISTANT. "
    "Answer the question using only the context below. "
    "Do not invent information. "
    "If the context does not contain enough information, "
    "say exactly: I don't have enough information "
    "to answer that."
)

UNGROUNDED_SYSTEM_PROMPT = (
    "POLICY ASSISTANT. Answer the question."
)

# Shared in-memory vector store components

_client = None

_embedding_function = None

_collection = None


def chunk_text(text, size=400, overlap=60):
    """Split text into overlapping character-based chunks."""

    if size <= 0:

        raise ValueError(
            "Chunk size must be positive."
        )

    if not 0 <= overlap < size:

        raise ValueError(
            "Overlap must be non-negative "
            "and smaller than chunk size."
        )

    chunks = []

    start = 0

    step = size - overlap

    while start + overlap < len(text):

        chunk = text[start:start + size]

        chunks.append(chunk)

        start += step

    return chunks


def load_policy_documents():
    """Load the five original policy documents."""

    policy_files = sorted(
        POLICY_DIR.glob("*.txt")
    )

    assert len(policy_files) == 5, (
        "Expected exactly five policy documents."
    )

    documents = {}

    for path in policy_files:

        documents[path.name] = path.read_text(
            encoding="utf-8"
        )

    return documents


def build_policy_chunks(
    size=CHUNK_SIZE,
    overlap=CHUNK_OVERLAP,
):
    """Create policy chunks with unique IDs and metadata."""

    documents = load_policy_documents()

    records = []

    for source, text in documents.items():

        chunks = chunk_text(
            text,
            size=size,
            overlap=overlap,
        )

        for index, chunk in enumerate(chunks):

            records.append(
                {
                    "id": f"{source}::{index}",
                    "text": chunk,
                    "metadata": {
                        "source": source,
                        "chunk": index,
                    },
                }
            )

    ids = [
        record["id"]
        for record in records
    ]

    assert len(ids) == len(set(ids))

    return records


def demonstrate_chunking():
    """Verify chunk boundaries and overlap behaviour."""

    print("=" * 70)
    print("PART D4 - DOCUMENT CHUNKING")
    print("=" * 70)

    sample = "".join(
        str(index % 10)
        for index in range(1000)
    )

    chunks = chunk_text(
        sample,
        size=400,
        overlap=60,
    )

    assert len(chunks) == 3

    assert chunks[0] == sample[0:400]

    assert chunks[1] == sample[340:740]

    assert chunks[2] == sample[680:1080]

    assert chunks[0][-60:] == chunks[1][:60]

    assert chunks[1][-60:] == chunks[2][:60]

    # Do not generate a final chunk containing
    # only text already covered by the previous chunk.

    boundary_text = "A" * 400

    assert len(
        chunk_text(boundary_text)
    ) == 1

    assert chunk_text("") == []

    print("Chunk size:", CHUNK_SIZE)

    print("Chunk overlap:", CHUNK_OVERLAP)

    print(
        "Step size:",
        CHUNK_SIZE - CHUNK_OVERLAP,
    )

    print("Chunk boundary tests: PASS")

    print("Overlap tests: PASS")

    print("Redundant final chunk test: PASS")

    print("Empty text test: PASS")


def print_chunk_summary(records):
    """Display document chunk counts and lengths."""

    documents = load_policy_documents()

    counts = Counter(
        record["metadata"]["source"]
        for record in records
    )

    print("\nPOLICY CHUNK SUMMARY")
    print("-" * 70)

    for source, text in documents.items():

        matching = [
            record
            for record in records
            if record["metadata"]["source"] == source
        ]

        lengths = [
            len(record["text"])
            for record in matching
        ]

        starts = [
            record["metadata"]["chunk"]
            * (CHUNK_SIZE - CHUNK_OVERLAP)
            for record in matching
        ]

        print("\nSource:", source)

        print("Document characters:", len(text))

        print("Number of chunks:", counts[source])

        print("Chunk lengths:", lengths)

        print("Chunk starting positions:", starts)

    print("\nTotal chunks:", len(records))

    print(
        "Unique chunk IDs:",
        len(
            {
                record["id"]
                for record in records
            }
        ),
    )

    expected_counts = {
        "cancellation_policy.txt": 2,
        "plan_change_policy.txt": 3,
        "recharge_and_refund_policy.txt": 3,
        "retention_offers_policy.txt": 3,
        "technical_support_policy.txt": 2,
    }

    assert dict(counts) == expected_counts

    assert len(records) == 13

    print("Reference chunk counts: PASS")


def build_vector_store(
    size=CHUNK_SIZE,
    overlap=CHUNK_OVERLAP,
    collection_name=None,
):
    """Build an in-memory ChromaDB cosine collection."""

    global _client

    global _embedding_function

    if _client is None:

        _client = chromadb.Client()

    if _embedding_function is None:

        _embedding_function = (
            SentenceTransformerEmbeddingFunction(
                model_name=EMBEDDING_MODEL
            )
        )

    if collection_name is None:

        collection_name = (
            f"tataplay_policies_{size}_{overlap}"
        )

    existing_names = {
        item.name
        if hasattr(item, "name")
        else item
        for item in _client.list_collections()
    }

    if collection_name in existing_names:

        _client.delete_collection(
            name=collection_name
        )

    collection = _client.create_collection(
        name=collection_name,
        embedding_function=_embedding_function,
        configuration={
            "hnsw": {
                "space": "cosine",
            }
        },
    )

    records = build_policy_chunks(
        size=size,
        overlap=overlap,
    )

    collection.add(
        ids=[
            record["id"]
            for record in records
        ],
        documents=[
            record["text"]
            for record in records
        ],
        metadatas=[
            record["metadata"]
            for record in records
        ],
    )

    assert collection.count() == len(records)

    return collection


def get_default_collection():
    """Initialise and reuse the default policy collection."""

    global _collection

    if _collection is None:

        _collection = build_vector_store()

    return _collection


def retrieve(query, k=3, collection=None):
    """Retrieve the most relevant policy chunks."""

    if not isinstance(query, str):

        raise TypeError(
            "Query must be a string."
        )

    if not query.strip():

        raise ValueError(
            "Query must not be empty."
        )

    if k <= 0:

        raise ValueError(
            "k must be positive."
        )

    if collection is None:

        collection = get_default_collection()

    number_of_results = min(
        k,
        collection.count(),
    )

    if number_of_results == 0:

        return []

    result = collection.query(
        query_texts=[query],
        n_results=number_of_results,
        include=[
            "documents",
            "metadatas",
            "distances",
        ],
    )

    retrieved = []

    for text, metadata, distance in zip(
        result["documents"][0],
        result["metadatas"][0],
        result["distances"][0],
    ):

        similarity = 1.0 - float(distance)

        retrieved.append(
            {
                "source": metadata["source"],
                "similarity": similarity,
                "text": text,
            }
        )

    return retrieved

def format_policy_context(results):
    """Format retrieved chunks using the required source markers."""

    return "\n\n".join(
        f"[{result['source']}]\n{result['text']}"
        for result in results
    )


def build_grounded_messages(question, results):
    """Construct the exact grounded policy prompt."""

    context = format_policy_context(results)

    user_message = (
        f"CONTEXT:\n{context}\n"
        f"QUESTION:\n{question}"
    )

    return [
        {
            "role": "system",
            "content": GROUNDED_SYSTEM_PROMPT,
        },
        {
            "role": "user",
            "content": user_message,
        },
    ]


def answer(
    question,
    collection=None,
    threshold=REJECTION_THRESHOLD,
):
    """Return a grounded policy answer and its sources."""

    results = retrieve(
        question,
        k=TOP_K,
        collection=collection,
    )

    if not results:

        return FALLBACK_ANSWER, []

    best_similarity = results[0]["similarity"]

    if best_similarity < threshold:

        return FALLBACK_ANSWER, []

    messages = build_grounded_messages(
        question,
        results,
    )

    response = call_llm(
        messages,
        temperature=0.0,
        max_tokens=300,
    )

    # Preserve retrieval order while removing
    # duplicate policy filenames.

    sources = list(
        dict.fromkeys(
            result["source"]
            for result in results
        )
    )

    return response, sources


def answer_ungrounded(question):
    """Answer without policy context or similarity rejection."""

    messages = [
        {
            "role": "system",
            "content": UNGROUNDED_SYSTEM_PROMPT,
        },
        {
            "role": "user",
            "content": question,
        },
    ]

    return call_llm(
        messages,
        temperature=0.0,
        max_tokens=300,
    )




def verify_vector_store(collection):
    """Validate stored documents, embeddings and metadata."""

    print("\n" + "=" * 70)
    print("CHROMADB VECTOR STORE")
    print("=" * 70)

    print("ChromaDB version:", chromadb.__version__)

    print("Storage mode: In-memory")

    print("Collection name:", collection.name)

    print("Embedding model:", EMBEDDING_MODEL)

    print("Configured distance metric: cosine")

    print("Collection configuration:", collection.configuration)

    print("Stored chunks:", collection.count())

    stored = collection.get(
        include=[
            "documents",
            "metadatas",
            "embeddings",
        ]
    )

    embeddings = stored["embeddings"]

    print("Stored embeddings:", len(embeddings))

    print(
        "Embedding dimensions:",
        len(embeddings[0]),
    )

    print(
        "Unique stored IDs:",
        len(set(stored["ids"])),
    )

    assert collection.count() == 13

    assert len(embeddings) == 13

    assert all(
        len(vector) == 384
        for vector in embeddings
    )

    assert len(set(stored["ids"])) == 13

    assert all(
        set(metadata.keys()) == {
            "source",
            "chunk",
        }
        for metadata in stored["metadatas"]
    )

    assert all(
        len(text) <= CHUNK_SIZE
        for text in stored["documents"]
    )

    print("Embedding validation: PASS")

    print("Metadata validation: PASS")

    print("Vector store validation: PASS")


def demonstrate_retrieval(collection):
    """Test semantic retrieval with representative questions."""

    queries = [
        (
            "My top-up money was deducted but the "
            "recharge did not go through. "
            "When will I get it back?"
        ),
        (
            "Which discount does a long-term subscriber "
            "who is likely to leave get?"
        ),
        "Who won the cricket world cup final?",
    ]

    print("\n" + "=" * 70)
    print("SEMANTIC RETRIEVAL DEMONSTRATIONS")
    print("=" * 70)

    for query in queries:

        print("\nQUESTION:", query)

        results = retrieve(
            query,
            k=TOP_K,
            collection=collection,
        )

        assert len(results) == TOP_K

        similarities = [
            result["similarity"]
            for result in results
        ]

        assert similarities == sorted(
            similarities,
            reverse=True,
        )

        for rank, result in enumerate(
            results,
            start=1,
        ):

            print("\nRank:", rank)

            print("Source:", result["source"])

            print(
                "Similarity:",
                f"{result['similarity']:.6f}",
            )

            print("Text:", result["text"])

    print("\nRetrieval output validation: PASS")


def main():
    """Run document chunking and vector retrieval checks."""

    demonstrate_chunking()

    records = build_policy_chunks()

    print_chunk_summary(records)

    collection = get_default_collection()

    verify_vector_store(collection)

    demonstrate_retrieval(collection)

    print("\n" + "=" * 70)

    print(
        "D4 CHUNKING AND VECTOR STORAGE: PASS"
    )

    print("=" * 70)


if __name__ == "__main__":
    main()
