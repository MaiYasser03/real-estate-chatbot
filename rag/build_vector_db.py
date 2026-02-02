from __future__ import annotations

import argparse
import json

from .vectorstore import FaissVectorStore


def load_jsonl(path: str):
    texts = []
    metas = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            texts.append(obj["text"])
            metas.append(obj.get("metadata", {}))
    return texts, metas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="rag_documents.jsonl", help="Path to JSONL documents")
    args = ap.parse_args()

    texts, metas = load_jsonl(args.input)
    store = FaissVectorStore()
    store.build(texts, metas)
    store.save()
    print("Vector DB built and saved.")


if __name__ == "__main__":
    main()

