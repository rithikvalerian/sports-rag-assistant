"""Read ./data/*.txt, chunk, embed, and store in Chroma."""
import pathlib
from rag import chunk_words, embed, col, db

db.delete_collection("study")
import rag
rag.col = db.get_or_create_collection("study", metadata={"hnsw:space": "cosine"})

total = 0
for path in sorted(pathlib.Path("data").glob("*.txt")):
    chunks = list(chunk_words(path.read_text(encoding="utf-8")))
    for i in range(0, len(chunks), 64):  # batch embedding calls
        batch = chunks[i:i + 64]
        rag.col.add(
            ids=[f"{path.stem}-{i + j}" for j in range(len(batch))],
            documents=batch,
            embeddings=embed(batch),
            metadatas=[{"source": path.stem}] * len(batch),
        )
    total += len(chunks)
    print(path.name, len(chunks), "chunks")
print("done:", total, "chunks")
