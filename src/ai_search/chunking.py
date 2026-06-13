# Databricks notebook source

# COMMAND ----------
# DBTITLE 1, Install
%pip install langchain langchain-community langchain-text-splitters pypdf --quiet
dbutils.library.restartPython()

# COMMAND ----------
# DBTITLE 1, Chunking
import os
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

loader = DirectoryLoader(
    "/Volumes/workspace/default/discharge_summaries",
    glob="**/*.pdf",
    loader_cls=PyPDFLoader
)
documents = loader.load()

text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
texts = text_splitter.split_documents(documents)

print(f"Number of documents: {len(documents)}")
print(f"Number of chunks: {len(texts)}")

# COMMAND ----------
# DBTITLE 1, Write to Delta with CDF
TABLE_NAME = "workspace.default.discharge_summaries_chunks"

rows = []
for i, chunk in enumerate(texts):        # texts not documents
    source = chunk.metadata.get("source", "")
    file_name = os.path.basename(source)
    page = chunk.metadata.get("page", -1)

    rows.append((
        i,
        chunk.page_content,
        source,
        file_name,
        i,
        page + 1,
    ))

df = spark.createDataFrame(rows, [
    "id",
    "content",
    "source_file",
    "file_name",
    "chunk_index",
    "page_number",
])

(df.write
   .format("delta")
   .option("delta.enableChangeDataFeed", "true")
   .mode("overwrite")
   .saveAsTable(TABLE_NAME))

print(f"Written {df.count()} chunks to {TABLE_NAME}")