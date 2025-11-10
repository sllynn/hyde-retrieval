# HyDE with MLflow ResponsesAgent

This repository provides an example implementation of Hypothetical Document Embeddings (HyDE) for retrieval-augmented generation (RAG), wrapped within the `mlflow.pyfunc.ResponsesAgent` interface. This allows for seamless integration with the MLflow ecosystem for deployment, management, and evaluation on Databricks.

## The HyDE Concept

Hypothetical Document Embeddings (HyDE) is a technique that improves vector-based search for RAG applications. Instead of directly using the embedding of a user's query to find relevant documents, HyDE first generates a *hypothetical* document that could plausibly answer the query. This generated document is often more similar in structure and content to the actual documents in the knowledge base.

The process is as follows:
1.  A user submits a query.
2.  An instruction-following language model (LLM) generates a hypothetical document that answers the query.
3.  This hypothetical document is embedded into a vector representation.
4.  The resulting embedding is used to search a vector database for similar, real documents.
5.  The retrieved real documents are then used as context for a final LLM call to generate a grounded answer to the original user query.

By using the embedding of a more detailed, hypothetical document, HyDE can often achieve better retrieval results than using the embedding of the typically short user query.

## Implementation with `mlflow.pyfunc.ResponsesAgent`

This project implements the HyDE technique within a class called `HyDEResponsesAgent`, which inherits from `mlflow.pyfunc.ResponsesAgent`. This structure is designed for building conversational AI agents and is optimized for use with MLflow's deployment and evaluation tools.

The core logic is contained in `hyde.py`. The `HyDEResponsesAgent.predict()` method executes the RAG pipeline:

1.  **Extract Query**: The user's most recent query is extracted from the request.
2.  **Generate Hypothetical Document**: An LLM is called to generate a synthetic document based on the user's query.
3.  **Retrieve Documents**: A vector search is performed using *both* the original user query and the newly generated hypothetical document to gather a comprehensive set of relevant context documents.
4.  **Generate Final Answer**: A final LLM call synthesizes an answer to the user's query, using only the retrieved documents as context.

## Notebook Example

The `HyDE example notebook.ipynb` provides a complete walkthrough of how to use, log, and register the `HyDEResponsesAgent`. The notebook demonstrates:

-   Setting up the necessary Databricks configuration (Vector Search Index, LLM and embedding endpoints).
-   Instantiating the `HyDEResponsesAgent`.
-   Logging the agent as an MLflow `pyfunc` model to the MLflow Model Registry.
-   Registering the model to Unity Catalog, linking it with the required Databricks resources.
-   Running predictions with the registered model.

### Usage

To run the example, you will need a Databricks workspace with the following resources configured:
-   A Databricks Vector Search Index.
-   Access to Databricks Foundation Model APIs or custom serving endpoints for generation and embeddings.

Open the `HyDE example notebook.ipynb` in your Databricks workspace, fill in your specific catalog, schema, and endpoint names in the configuration cells, and run the notebook.
