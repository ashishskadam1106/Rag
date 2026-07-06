from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import  OpenAIEmbeddings
from langchain_qdrant import QdrantVectorStore

pdf_path =Path(__file__).parent / "node_js.pdf"

loader= PyPDFLoader(file_path=pdf_path)
docs=loader.load()

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size =1000,
    chunk_overlap=400
)

chunks =text_splitter.split_documents(documents=docs)

# open ai embadding
embadding = OpenAIEmbeddings(
    model="text-embadding-3-large",

)

vector_store = QdrantVectorStore.from_documents(
    documents=chunks,
    embedding=embadding,
    url="http://localhost:6333",
    collection_name="learning"
)


print("indexing is done ...")
# print(vector_store)