import numpy as np
from nanovectordb import (
    build_vocab,
    build_cooccurrence_matrix,
    get_word_embeddings,
    NanoVectorDB
)

corpus = [
    "transformers are the foundation of modern language models",
    "attention mechanism allows the model to focus on relevant words",
    "neural networks learn by adjusting weights through backpropagation",
    "gradient descent minimizes the loss function during training",
    "embeddings represent words as dense vectors in high dimensional space",
    "convolutional networks are powerful for image recognition tasks",
    "recurrent networks process sequential data like text and audio",
    "self attention computes relationships between all words in a sentence",
    "fine tuning adapts a pretrained model to a specific task",
    "tokenization splits raw text into smaller units called tokens",
    "the encoder maps input text into a continuous representation",
    "the decoder generates output tokens one step at a time",
    "large language models are trained on massive text datasets",
    "reinforcement learning trains agents by rewarding correct behavior",
    "vector search finds the most similar items in an embedding space",
    "dimensionality reduction compresses high dimensional data into fewer dimensions",
    "softmax converts raw scores into a probability distribution",
    "layer normalization stabilizes training in deep neural networks",
    "the residual connection adds the input back to the output of a layer",
    "pretraining on large data followed by fine tuning is very effective",
]

# build
print("building vocab...")
vocab = build_vocab(corpus)
print(f"vocab size: {len(vocab)}")

print("building co-occurrence matrix...")
cooc = build_cooccurrence_matrix(corpus, vocab, window_size=3)

print("running SVD...")
word_vectors = get_word_embeddings(cooc, embedding_dim=32)
print(f"word vectors shape: {word_vectors.shape}")

# insert
print("\ninserting corpus into vector DB...")
db = NanoVectorDB(vocab, word_vectors)
for sentence in corpus:
    db.insert(sentence)
print(f"inserted {len(db.documents)} documents")

# search
print("\n--- search ---")
queries = [
    "how does attention work in neural networks",
    "how do we train a model",
    "what are word vectors",
]

for query in queries:
    print(f"\nQUERY: '{query}'")
    results = db.search(query, top_k=3)
    for i, r in enumerate(results):
        print(f"  {i+1}. [{r['score']}]  {r['document']}")

# similarity
print("\n--- similarity pairs ---")
pairs = [
    ('neural',   'networks'),
    ('encoder',  'decoder'),
    ('training', 'loss'),
    ('attention','model'),
    ('vector',   'search'),
]
for w1, w2 in pairs:
    sim = np.dot(word_vectors[vocab[w1]], word_vectors[vocab[w2]])
    print(f"{w1:12} vs {w2:12} → {sim:.4f}")