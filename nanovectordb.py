"""
Full implementation of a Vector Database from scratch, all of it in this single file.
No external ML libraries. Just numpy.
"""
import re
import numpy as np


def tokenize(text):
    # lowercase and strip punctuation, then split on whitespace
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    return text.split()


def build_vocab(corpus):
    # one integer id per unique token, assigned in order of first appearance
    vocab = {}
    for sentence in corpus:
        for token in tokenize(sentence):
            if token not in vocab:
                vocab[token] = len(vocab)
    return vocab


def build_cooccurrence_matrix(corpus, vocab, window_size=3):
    # matrix[i][j] = how many times word_i appeared within window_size of word_j
    # this is the raw meaning representation — a word is defined by its neighbors
    V = len(vocab)
    matrix = np.zeros((V, V), dtype=np.float32)

    for sentence in corpus:
        tokens = tokenize(sentence)
        indices = [vocab[t] for t in tokens if t in vocab]

        for center_pos, center_idx in enumerate(indices):
            start = max(0, center_pos - window_size)
            end   = min(len(indices), center_pos + window_size + 1)

            for context_pos in range(start, end):
                if context_pos == center_pos:
                    continue
                context_idx = indices[context_pos]
                matrix[center_idx][context_idx] += 1.0

    return matrix


def get_word_embeddings(cooc_matrix, embedding_dim=32):
    # SVD: cooc ≈ U * S * Vt
    # U rows are word vectors, S tells us importance of each dimension
    # we keep only top embedding_dim dimensions — signal, not noise
    # L2 normalize so dot product == cosine similarity during search
    U, S, Vt = np.linalg.svd(cooc_matrix, full_matrices=False)
    embeddings = U[:, :embedding_dim]

    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1, norms)
    embeddings = embeddings / norms

    return embeddings


def embed_sentence(sentence, vocab, word_vectors):
    # average the word vectors of all known tokens in the sentence
    # unknown tokens are silently skipped — this is the OOV problem
    # L2 normalize because averaging shrinks the vector length
    tokens = tokenize(sentence)
    vectors = []

    for token in tokens:
        if token in vocab:
            vectors.append(word_vectors[vocab[token]])

    if len(vectors) == 0:
        return np.zeros(word_vectors.shape[1])

    sentence_vec = np.mean(vectors, axis=0)

    norm = np.linalg.norm(sentence_vec)
    if norm > 0:
        sentence_vec = sentence_vec / norm

    return sentence_vec


class NanoVectorDB:
    """
    A minimal vector database.
    insert: embed text and store.
    search: embed query, return top_k closest documents by cosine similarity.
    """

    def __init__(self, vocab, word_vectors):
        self.vocab        = vocab
        self.word_vectors = word_vectors
        self.vectors      = []
        self.documents    = []

    def insert(self, text):
        vec = embed_sentence(text, self.vocab, self.word_vectors)
        self.vectors.append(vec)
        self.documents.append(text)

    def search(self, query_text, top_k=3):
        # brute force — O(n*d) — fine for small corpora
        # for scale, replace this with HNSW
        query_vec = embed_sentence(query_text, self.vocab, self.word_vectors)
        scores = [np.dot(query_vec, v) for v in self.vectors]
        top_indices = np.argsort(scores)[::-1][:top_k]

        results = []
        for idx in top_indices:
            results.append({
                "score"    : round(float(scores[idx]), 4),
                "document" : self.documents[idx]
            })
        return results