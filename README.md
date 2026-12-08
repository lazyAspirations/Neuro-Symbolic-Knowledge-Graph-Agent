# Neuro-Symbolic Knowledge Graph + Agentic RAG Mini-System

A compact prototype combining **symbolic knowledge graph reasoning & rule verification** with **neural/vector evidence retrieval** inside a **multi-step agentic workflow**. Designed to demonstrate neuro-symbolic AI principles—bridging formal graph constraints/prerequisites with retrieval-grounded reasoning.

## Architecture Diagram

```text
                        +-----------------------+
                        |      User Query       |
                        +-----------+-----------+
                                    |
                                    v
                     +------------------------------+
                     |  Agentic Goal & Plan Router  |
                     +---------------+--------------+
                                     |
                 +-------------------+-------------------+
                 | (Symbolic Branch)                     | (Neural Branch)
                 v                                       v
   +---------------------------+           +---------------------------+
   |  Symbolic Knowledge Graph |           |  Neural / Vector Retriever|
   |  (NetworkX + Relations +  |           |  (TF-IDF Cosine Index /   |
   |   Prerequisite Rules)     |           |   Swappable Embeddings)   |
   +-------------+-------------+           +-------------+-------------+
                 |                                       |
                 | Verified Facts / Violations           | Top-k Passages
                 +-------------------+-------------------+
                                     |
                                     v
                     +------------------------------+
                     |   Neuro-Symbolic Synthesizer |
                     |   & Groundedness Check       |
                     +---------------+--------------+
                                     |
                                     v
                        +-----------------------+
                        |   Structured Output   |
                        +-----------------------+