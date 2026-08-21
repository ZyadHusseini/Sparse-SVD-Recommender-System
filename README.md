# Sparse SVD Recommender System

Matrix-factorisation recommender built on sparse user–item interaction data,
using truncated SVD with BM25-weighted interactions to learn latent user and
item representations and generate top-N recommendations.

**Author:** [Zyad Husseini](https://www.zyadhusseini.com) — MSc Data Analytics,
Kedge Business School

## Approach

Implicit-feedback interactions are held as a `scipy.sparse` matrix rather than a
dense one — the interaction matrix is overwhelmingly zeros, and densifying it is
the fastest way to run out of memory on a real catalogue.

- **BM25 weighting** on the interaction matrix before factorisation. Raw
  interaction counts let heavy users and blockbuster items dominate the latent
  space; BM25 damps both, so the factors describe preference rather than
  activity volume.
- **Truncated SVD** (`sklearn.decomposition`, `scipy.sparse.linalg`) to project
  users and items into a shared low-rank latent space.
- **Top-N generation** by scoring candidate items against a user's latent vector.
- Benchmarked against `implicit` and `lightfm` as reference implementations.

## Stack

`numpy` · `pandas` · `scipy.sparse` · `scikit-learn` · `implicit` · `lightfm` ·
`cloudpickle`

## Notebook

[`SVD-FACTORIZATION.ipynb`](SVD-FACTORIZATION.ipynb) — data loading, BM25
weighting, factorisation, and recommendation generation end to end.

---

**Zyad Husseini** — data analyst and economist working between France and Egypt.
*Also written Ziad, Zeyad or Ziyad Husseini.*
[Portfolio](https://www.zyadhusseini.com) ·
[LinkedIn](https://www.linkedin.com/in/zyadmhr/) ·
[GitHub](https://github.com/ZyadHusseini)
