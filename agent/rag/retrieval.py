import os
from rank_bm25 import BM25Okapi


class Retriever:
    def __init__(self, docs_path="docs"):
        self.docs_path = docs_path
        self.chunks = self.load_chunks()
        self.tokenized = [c["text"].split() for c in self.chunks]
        self.bm25 = BM25Okapi(self.tokenized)

    def load_chunks(self):
        chunks = []
        for fname in os.listdir(self.docs_path):
            if fname.endswith(".md"):
                with open(
                    os.path.join(self.docs_path, fname), "r", encoding="utf-8"
                ) as f:
                    text = f.read()
                paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]

                # Merge headers with their content for better context
                merged_paragraphs = []
                i = 0
                while i < len(paragraphs):
                    para = paragraphs[i]
                    # Check if this is a header (starts with #)
                    if para.startswith("#"):
                        # Try to merge with next paragraph if it exists and is not a header
                        if i + 1 < len(paragraphs) and not paragraphs[i + 1].startswith(
                            "#"
                        ):
                            merged = f"{para}\n\n{paragraphs[i + 1]}"
                            merged_paragraphs.append(merged)
                            i += 2  # Skip both header and content
                        else:
                            # Header with no following content, keep as is
                            merged_paragraphs.append(para)
                            i += 1
                    else:
                        # Regular paragraph, keep as is
                        merged_paragraphs.append(para)
                        i += 1

                for i, p in enumerate(merged_paragraphs):
                    chunks.append(
                        {
                            "chunk_id": f"{fname}::chunk{i}",
                            "text": p,
                            "filename": fname,
                            "index": i,
                        }
                    )
        return chunks

    def retrieve(self, query, top_k=5):
        scores = self.bm25.get_scores(query.split())
        top_idx = scores.argsort()[-top_k:][::-1]

        return [
            {
                "chunk_id": self.chunks[i]["chunk_id"],
                "text": self.chunks[i]["text"],
                "score": float(scores[i]),
            }
            for i in top_idx
        ]
