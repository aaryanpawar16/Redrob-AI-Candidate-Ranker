#!/usr/bin/env python3
"""
Optional pre-computation step: downloads and caches the sentence-transformers model.
Run ONCE before going offline / before ranking step.

    python pre_compute.py

This is NOT required if running in TF-IDF mode (default offline fallback).
"""
import sys

def main():
    print("Downloading sentence-transformers model: all-MiniLM-L6-v2")
    print("This requires internet access and ~80MB download.")
    print("Once cached, rank.py will use it automatically (offline-safe).")
    try:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer("all-MiniLM-L6-v2")
        print("Model cached successfully.")
        print("rank.py will automatically use this model for better semantic similarity.")
    except Exception as e:
        print(f"Download failed: {e}")
        print("rank.py will fall back to TF-IDF cosine similarity (still competitive).")
        sys.exit(1)

if __name__ == "__main__":
    main()
