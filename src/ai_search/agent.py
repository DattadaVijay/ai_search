# Databricks notebook source

# COMMAND ----------
# DBTITLE 1, Config
import uuid
import mlflow
from mlflow.pyfunc import ResponsesAgent
from mlflow.types.responses import ResponsesAgentRequest, ResponsesAgentResponse
from mlflow.models.resources import DatabricksVectorSearchIndex, DatabricksServingEndpoint
from databricks_langchain import VectorSearchRetrieverTool, ChatDatabricks
from databricks.vector_search.client import VectorSearchClient
from langchain_core.tools import tool
from langchain.agents import create_agent

ANN_INDEX    = "workspace.default.discharge_summaries_chunks_index"
HYBRID_INDEX = "workspace.default.discharge_summaries_chunks_ft_index"
VS_ENDPOINT  = "ai_search_clinical_endpoint"
LLM          = "databricks-meta-llama-3-3-70b-instruct"
UC_MODEL     = "workspace.default.clinical_rag_agent"

SYSTEM_PROMPT = """You are a clinical data assistant for the ICMR stroke rehabilitation study.

For every query you MUST:
1. Call BOTH search_ann and search_hybrid tools in parallel
2. Return a comparison table:
   | Tool | ICD Code Found | Page | Content Preview |
3. Write a final answer based on the best results

Rules:
- search_ann uses pure vector similarity — may blur exact codes like I63.5 vs I63.4
- search_hybrid uses ANN + BM25 via RRF — precise on exact codes AND context aware
- Always trust search_hybrid over search_ann
"""

# COMMAND ----------
# DBTITLE 1, Define tools
ann_tool = VectorSearchRetrieverTool(
    index_name=ANN_INDEX,
    tool_name="search_ann",
    tool_description="Searches clinical notes using pure vector similarity (ANN). May blur exact ICD codes.",
    columns=["id", "content", "file_name", "page_number"],
    num_results=3,
)

vsc          = VectorSearchClient()
hybrid_index = vsc.get_index(endpoint_name=VS_ENDPOINT, index_name=HYBRID_INDEX)

@tool
def search_hybrid(query: str) -> str:
    """Searches clinical notes using hybrid RRF — combines ANN semantic search and BM25 exact match. Precise on ICD codes AND context aware."""
    results = hybrid_index.similarity_search(
        query_text=query,
        columns=["id", "content", "file_name", "page_number"],
        num_results=3,
        query_type="hybrid",
    )
    rows = results.get("result", {}).get("data_array", [])
    if not rows:
        return "No results found."
    return "\n\n".join([
        f"chunk_id: {r[0]}\nfile: {r[2]}\npage: {r[3]}\ncontent: {r[1]}"
        for r in rows
    ])

# COMMAND ----------
# DBTITLE 1, Build and test agent
llm   = ChatDatabricks(endpoint=LLM)
agent = create_agent(
    model=llm,
    tools=[ann_tool, search_hybrid],
    system_prompt=SYSTEM_PROMPT,
)

result = agent.invoke({
    "messages": [{"role": "user", "content": "Show me all patients diagnosed with I63.5"}]
})
print(result["messages"][-1].content)

# COMMAND ----------
# DBTITLE 1, Wrap as ResponsesAgent
mlflow.langchain.autolog()

class ClinicalRAGAgent(ResponsesAgent):

    def _build_agent(self):
        from databricks_langchain import VectorSearchRetrieverTool, ChatDatabricks
        from databricks.vector_search.client import VectorSearchClient
        from langchain_core.tools import tool
        from langchain.agents import create_agent

        ann_tool = VectorSearchRetrieverTool(
            index_name=ANN_INDEX,
            tool_name="search_ann",
            tool_description="Searches clinical notes using pure vector similarity (ANN). May blur exact ICD codes.",
            columns=["id", "content", "file_name", "page_number"],
            num_results=3,
        )

        vsc          = VectorSearchClient()
        hybrid_index = vsc.get_index(endpoint_name=VS_ENDPOINT, index_name=HYBRID_INDEX)

        @tool
        def search_hybrid(query: str) -> str:
            """Searches clinical notes using hybrid RRF — combines ANN semantic search and BM25 exact match. Precise on ICD codes AND context aware."""
            results = hybrid_index.similarity_search(
                query_text=query,
                columns=["id", "content", "file_name", "page_number"],
                num_results=3,
                query_type="hybrid",
            )
            rows = results.get("result", {}).get("data_array", [])
            if not rows:
                return "No results found."
            return "\n\n".join([
                f"chunk_id: {r[0]}\nfile: {r[2]}\npage: {r[3]}\ncontent: {r[1]}"
                for r in rows
            ])

        llm = ChatDatabricks(endpoint=LLM)
        return create_agent(
            model=llm,
            tools=[ann_tool, search_hybrid],
            system_prompt=SYSTEM_PROMPT,
        )

    def predict(self, request: ResponsesAgentRequest) -> ResponsesAgentResponse:
        import uuid
        messages = [
            {"role": m.role, "content": m.content[0].text if isinstance(m.content, list) else m.content}
            for m in request.input
            if hasattr(m, "role")
        ]
        result  = self._build_agent().invoke({"messages": messages})
        content = result["messages"][-1].content

        return ResponsesAgentResponse(
            id=f"resp_{uuid.uuid4().hex}",
            output=[self.create_text_output_item(
                id=f"msg_{uuid.uuid4().hex}",
                text=content,
            )]
        )

    def predict_stream(self, request: ResponsesAgentRequest):
        import uuid
        messages = [
            {"role": m.role, "content": m.content[0].text if isinstance(m.content, list) else m.content}
            for m in request.input
            if hasattr(m, "role")
        ]
        result  = self._build_agent().invoke({"messages": messages})
        content = result["messages"][-1].content

        yield self.create_text_delta(
            item_id=f"msg_{uuid.uuid4().hex}",
            text=content,
        )

# COMMAND ----------
# DBTITLE 1, Test ResponsesAgent locally
agent_instance = ClinicalRAGAgent()
response = agent_instance.predict(ResponsesAgentRequest(**{
    "input": [{"role": "user", "content": "Show me all patients diagnosed with I63.5"}]
}))
print(response.output[0].content[0]["text"])

# COMMAND ----------
# DBTITLE 1, Log and register to Unity Catalog
mlflow.set_registry_uri("databricks-uc")

with mlflow.start_run(run_name="clinical_rag_agent"):
    logged = mlflow.pyfunc.log_model(
        artifact_path="agent",
        python_model=ClinicalRAGAgent(),
        pip_requirements=[
            "databricks-langchain",
            "databricks-vectorsearch",
            "langchain",
            "langgraph>=1.2.0",
            f"mlflow=={mlflow.__version__}",
        ],
        input_example={
            "input": [{"role": "user", "content": "Show me all patients diagnosed with I63.5"}]
        },
        resources=[
            DatabricksVectorSearchIndex(index_name=ANN_INDEX),
            DatabricksVectorSearchIndex(index_name=HYBRID_INDEX),
            DatabricksServingEndpoint(endpoint_name=LLM),
        ],
        registered_model_name=UC_MODEL,
    )
    print(f"Registered: {logged.model_uri}")

# COMMAND ----------
# DBTITLE 1, Update serving endpoint to latest version
from databricks.sdk import WorkspaceClient
from databricks.sdk.service.serving import ServedEntityInput

w             = WorkspaceClient()
mlflow_client = mlflow.MlflowClient()

versions      = mlflow_client.search_model_versions(f"name='{UC_MODEL}'")
if not versions:
    raise ValueError(f"No versions found for '{UC_MODEL}'. Run the log cell first.")

latest        = max(versions, key=lambda v: int(v.version))
model_version = latest.version
print(f"Updating endpoint to model version: {model_version}")

try:
    w.serving_endpoints.update_config(
        name="dev_dattada_vijay_clinical-rag-agent-endpoint",
        served_entities=[
            ServedEntityInput(
                entity_name=UC_MODEL,
                entity_version=str(model_version),
                workload_size="Small",
                scale_to_zero_enabled=True,
            )
        ]
    )
    print("Endpoint updated successfully.")
except Exception as e:
    print(f"Error: {e}")