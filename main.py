import os
from contextlib import asynccontextmanager
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from woocommerce import API
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from mangum import Mangum
load_dotenv(override=True)

wcapi = API(
    url=os.getenv("WOO_URL"),
    consumer_key=os.getenv("WOO_CONSUMER_KEY"),
    consumer_secret=os.getenv("WOO_CONSUMER_SECRET"),
    version="wc/v3",
    timeout=20,
)

embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")
vector_store: InMemoryVectorStore | None = None


def clean_html(raw_html: str) -> str:
    return BeautifulSoup(raw_html or "", "html.parser").get_text(separator=" ", strip=True)


def sync_woocommerce_products() -> int:
    """Fetch 20 published WooCommerce products for quick testing."""
    global vector_store
    docs: list[Document] = []

    products = wcapi.get(
        "products",
        params={"status": "publish", "per_page": 70, "page": 1}
    ).json()

    if isinstance(products, list):
        for p in products:
            categories = ", ".join(c["name"] for c in p.get("categories", []))
            attributes = ", ".join(
                f"{a['name']}: {', '.join(a.get('options', []))}"
                for a in p.get("attributes", [])
            )
            desc = clean_html(p.get("short_description") or p.get("description"))

            content = (
                f"Product Name: {p.get('name')}\n"
                f"Price: ₹{p.get('price')} (Regular Price: ₹{p.get('regular_price')})\n"
                f"Stock Status: {p.get('stock_status')}\n"
                f"Categories: {categories}\n"
                f"Attributes: {attributes}\n"
                f"Description: {desc}\n"
                f"Product URL: {p.get('permalink')}"
            )
            docs.append(Document(page_content=content, metadata={"product_id": p.get("id")}))

    vector_store = InMemoryVectorStore.from_documents(docs, embeddings)
    return len(docs)


@asynccontextmanager
async def lifespan(app: FastAPI):
    count = sync_woocommerce_products()
    print(f"Indexed {count} WooCommerce products into RAG!")
    yield


app = FastAPI(lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:4200",
                   "https://woocom-9jo2.onrender.com",
                   "https://lanesofindia.com"],
    allow_methods=["*"],
    allow_headers=["*"],
)

prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a helpful store shopping assistant. Recommend products and answer questions "
        "using ONLY the WooCommerce catalog below. Always include the Product URL and price when "
        "recommending an item. If nothing matches, say so politely.\n\nCatalog:\n{context}"
    ),
    ("human", "{question}")
])


class AskRequest(BaseModel):
    question: str


@app.post("/sync")
def trigger_sync():
    count = sync_woocommerce_products()
    return {"status": "synced", "products_indexed": count}
@app.get("/test")
def home():
    return "All is OK"

@app.post("/ask")
def ask_store(req: AskRequest):
    if not vector_store:
        return {"answer": "Catalog is still loading. Please try again in a moment."}

    relevant_docs = vector_store.similarity_search(req.question, k=10)
    context = "\n---\n".join(d.page_content for d in relevant_docs)

    response = (prompt | llm).invoke({"context": context, "question": req.question})
    answer = (
        response.content
        if isinstance(response.content, str)
        else "".join(b["text"] for b in response.content if b.get("type") == "text")
    )
    return {"answer": answer}