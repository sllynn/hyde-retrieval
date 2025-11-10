from typing import List, Dict, Any
from uuid import uuid4

import mlflow
from mlflow.entities import SpanType
from mlflow.models import ModelConfig
from mlflow.pyfunc import ResponsesAgent
from mlflow.types.responses import ResponsesAgentRequest, ResponsesAgentResponse

from databricks.sdk import WorkspaceClient
from databricks_openai import VectorSearchRetrieverTool


model_config = ModelConfig(development_config="./config.yaml")


class HyDEResponsesAgent(ResponsesAgent):
    def __init__(self):
        """
        retriever: your vector retriever with .search(text, top_k) -> List[Dict]
        model_endpoint_name: Databricks foundation model or custom endpoint to generate synthetic doc
        """

        w = WorkspaceClient()
        self.client = w.serving_endpoints.get_open_ai_client()

        retriever = VectorSearchRetrieverTool(
            index_name=model_config.get("vector_search_index"),
            text_column=model_config.get("text_col"),
            embedding_model_name=model_config.get("embedder"),
        )

        self.retriever = retriever

    def _extract_user_query(self, request: ResponsesAgentRequest) -> str:
        for msg in reversed(request.input):
            if msg.role == "user":
                content = msg.content
                if isinstance(content, list):
                    for c in content:
                        if c.get("type") in ("input_text", "output_text", "text") and "text" in c:
                            return c["text"]
                elif isinstance(content, str):
                    return content
        return ""

    def _generate_hypothetical_doc(self, user_query: str) -> str:
        messages = [
            {"role": "system", "content": "Generate a concise, fabricated example document that could plausibly be used to answer the user's query. Do not include any explanatory text, only the example document."},
            {"role": "user", "content": user_query},
        ]
        return self._call_llm(messages)
      
    @mlflow.trace(span_type=SpanType.CHAT_MODEL)
    def _call_llm(self, messages):
        resp = self.client.chat.completions.create(model=model_config.get("llm"), messages=messages)
        return resp.choices[0].message.content

    def _retrieve(self, queries: List[str], top_k: int = 6) -> List[Dict[str, Any]]:
        results = []
        for q in queries:
            results.extend(self.retriever.execute(q, num_results=top_k, openai_client=self.client))
        return results

    def _format_context(self, chunks: List[Dict[str, Any]]) -> str:
        texts = []
        for r in chunks:
            t = r.get("chunk_text") or r.get("text") or r.get("content")
            if t:
                texts.append(t)
        return "\n\n".join(texts)

    def predict(self, request: ResponsesAgentRequest) -> ResponsesAgentResponse:
        user_query = self._extract_user_query(request)
        synthetic_doc = self._generate_hypothetical_doc(user_query)  # HyDE step
        retrieved = self._retrieve([user_query, synthetic_doc], top_k=6)
        context = self._format_context(retrieved)
        messages = [
            {"role": "system", "content": "Answer using only the provided context. Cite if needed."},
            {"role": "user", "content": f"Question: {user_query}\n\nContext:\n{context}"},
        ]
        output_text = self._call_llm(messages)

        item = self.create_text_output_item(text=output_text, id=str(uuid4()))
        return ResponsesAgentResponse(output=[item])

mlflow.models.set_model(HyDEResponsesAgent())
