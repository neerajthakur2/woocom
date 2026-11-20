import os
import pickle
import logging
from contextlib import asynccontextmanager
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from woocommerce import API
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.vectorstores import FAISS
from langchain_cohere import CohereEmbeddings
from langchain_openai import ChatOpenAI

load_dotenv(override=True)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

FAISS_INDEX_PATH = "faiss_index"
DOCS_CACHE_PATH = "docs_cache.pkl"

wcapi = API(
    url=os.getenv("WOO_URL"),
    consumer_key=os.getenv("WOO_CONSUMER_KEY"),
    consumer_secret=os.getenv("WOO_CONSUMER_SECRET"),
    version="wc/v3",
    timeout=20,
)

embeddings = CohereEmbeddings(
    model="embed-english-light-v3.0",
    cohere_api_key=os.getenv("COHERE_API_KEY"),
)

llm = ChatOpenAI(
    model="openai/gpt-oss-120b",
    api_key=os.getenv("GROQ_API_KEY"),
    base_url="https://" + "api." + "groq.com" + "/openai/v1",
    timeout=15,
    max_retries=1,
)

vector_store: FAISS | None = None
all_docs: list[Document] = []


def clean_html(raw_html: str) -> str:
    return BeautifulSoup(raw_html or "", "html.parser").get_text(separator=" ", strip=True)


def sync_woocommerce_products() -> int:
    """Fetch ALL published WooCommerce products, build FAISS index, and save to disk."""
    global vector_store, all_docs
    docs: list[Document] = []
    page = 1

    while True:
        products = wcapi.get(
            "products",
            params={"status": "publish", "per_page": 100, "page": page}
        ).json()

        if not isinstance(products, list) or len(products) == 0:
            break

        for p in products:
            cat_list = [c["name"] for c in p.get("categories", [])]
            categories = ", ".join(cat_list)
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
                f"Product URL: {p.get('permalink')}\n"
                f"Description: {desc}"
            )
            docs.append(
                Document(
                    page_content=content,
                    metadata={
                        "product_id": p.get("id"),
                        "categories": [c.lower() for c in cat_list],
                    },
                )
            )

        if len(products) < 100:
            break
        page += 1

    all_docs = docs
    if docs:
        vector_store = FAISS.from_documents(docs, embeddings)
        vector_store.save_local(FAISS_INDEX_PATH)
        with open(DOCS_CACHE_PATH, "wb") as f:
            pickle.dump(all_docs, f)

    return len(docs)


@asynccontextmanager
async def lifespan(app: FastAPI):
    global vector_store, all_docs
    if os.path.exists(FAISS_INDEX_PATH) and os.path.exists(DOCS_CACHE_PATH):
        logger.info("Loading existing FAISS index and docs from disk...")
        vector_store = FAISS.load_local(
            FAISS_INDEX_PATH,
            embeddings,
            allow_dangerous_deserialization=True,
        )
        with open(DOCS_CACHE_PATH, "rb") as f:
            all_docs = pickle.load(f)
        logger.info(f"Loaded {len(all_docs)} cached WooCommerce products!")
    else:
        logger.info("No local index found. Syncing WooCommerce products on startup...")
        count = sync_woocommerce_products()
        logger.info(f"Indexed {count} WooCommerce products into RAG!")
    yield


app = FastAPI(lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["https://lanesofindia.com"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a helpful store shopping assistant. Recommend products and answer questions "
        "using ONLY the WooCommerce catalog below. When asked how many products exist in a "
        "category, give the exact count and list them with their Product URL and price. "
        "If nothing matches, say so politely.\n\nCatalog:\n{context}"
    ),
    ("human", "{question}")
])


class AskRequest(BaseModel):
    question: str


@app.get("/")
def home():
    return "Hello World"


@app.post("/test")
def testing():
    return "Hello World"


@app.post("/sync")
def trigger_sync():
    count = sync_woocommerce_products()
    return {"status": "synced", "products_indexed": count}


@app.post("/ask")
async def ask_store(req: AskRequest):
    if not vector_store:
        return {"answer": "Catalog is still loading. Please try again in a moment."}

    try:
        q_lower = req.question.lower()

        # Exact category match first (capped to 15 items to stay under Groq's 8,000 TPM limit)
        matched_docs = [
            d for d in all_docs
            if any(cat in q_lower for cat in d.metadata.get("categories", []))
        ]

        if matched_docs:
            logger.info(f"1. Exact category match found {len(matched_docs)} products.")
            total_in_category = len(matched_docs)
            relevant_docs = matched_docs[:15]
            header = f"(Total matching products in category: {total_in_category})\n"
        else:
            logger.info("1. Searching vector store...")
            relevant_docs = await vector_store.asimilarity_search(req.question, k=6)
            header = ""

        # Put Product URL above Description so trimming never cuts off the URL
        context = header + "\n---\n".join(d.page_content[:450] for d in relevant_docs)

        logger.info("2. Calling Groq LLM...")
        response = await (prompt | llm).ainvoke({"context": context, "question": req.question})

        logger.info("3. Returning response.")
        return {"answer": response.content}
    except Exception as e:
        logger.error(f"Error in /ask: {e}")
        raise HTTPException(status_code=500, detail=str(e))
