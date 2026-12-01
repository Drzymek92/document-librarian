# Search Design Notes

Design notes on why this catalog fuses two retrievers, part of the Document Librarian demo corpus.

## Lexical search

BM25 ranks chunks by exact term overlap, weighted by how rare each term is. It is unbeatable on
identifiers, error codes and product names, and it needs no model at all.

## Semantic search

Dense embeddings map text to vectors so that paraphrases land close together. A question can
match a passage that shares none of its words, but rare literal tokens tend to get smoothed away.

## Reciprocal rank fusion

The two result lists are fused by rank, not by score: each chunk earns one over sixty plus its
rank in every list it appears in. Raw BM25 scores and cosine similarities live on different
scales, so fusing ranks needs no per-corpus tuning, and a chunk both retrievers like rises above
one that only a single retriever ranked first.
