# Stage 4: Load the FAQ, turn each section into an embedding, and search by meaning.

from pathlib import Path

from sentence_transformers import SentenceTransformer, util

FAQ_PATH = Path(__file__).parent / "faq.md"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"


def load_faq_chunks(path):
    """Split the FAQ file into chunks, one per '## ' section."""
    text = path.read_text()
    chunks = []
    for section in text.split("## "):
        section = section.strip()
        # Skip empty pieces and the '# Tony's Pizza FAQ' title.
        if section and not section.startswith("# "):
            chunks.append(section)
    return chunks


# These run once, when the program starts.
print("Loading embedding model...")
embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)

faq_chunks = load_faq_chunks(FAQ_PATH)

# Turn every chunk into a vector of numbers that represents its meaning.
faq_embeddings = embedding_model.encode(faq_chunks, convert_to_tensor=True)


def search_knowledge(question, top_k=2):
    """Return the top_k FAQ chunks most similar in meaning to the question, with scores."""
    question_embedding = embedding_model.encode(question, convert_to_tensor=True)

    # Compare the question's vector with every chunk's vector.
    scores = util.cos_sim(question_embedding, faq_embeddings)[0]

    # Pair each score with its chunk, then sort from most to least similar.
    scored_chunks = []
    for chunk, score in zip(faq_chunks, scores):
        scored_chunks.append((float(score), chunk))
    scored_chunks.sort(reverse=True)

    return scored_chunks[:top_k]


# Run this file directly to test the search without the agent.
if __name__ == "__main__":
    while True:
        question = input("\nQuestion (or 'quit'): ")
        if question.lower() == "quit":
            break
        for score, chunk in search_knowledge(question):
            first_line = chunk.splitlines()[0]
            print(f"  {score:.2f}  {first_line}")