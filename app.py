import os
import re
import asyncio
import aiohttp
from flask import Flask, render_template, request
from dotenv import load_dotenv
from langchain.prompts import PromptTemplate
from langchain_community.chat_models import ChatOllama
from langchain.chains import LLMChain

# ---------------------------
# Load .env
# ---------------------------
load_dotenv()
SERPER_API_KEY = os.getenv("SERPER_API_KEY")
SERPER_URL = "https://google.serper.dev/search"
OLLAMA_MODEL_NAME = "deepseek-r1:1.5b"

# ---------------------------
# Flask App
# ---------------------------
app = Flask(__name__)

# ---------------------------
# Utility Functions
# ---------------------------
def remove_think_tags(text: str) -> str:
    """Remove <think>...</think> tags from text."""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


# ---------------------------
# Step 1: Search using Serper API
# ---------------------------
async def fetch_search_results(query):
    headers = {"X-API-KEY": SERPER_API_KEY, "Content-Type": "application/json"}
    payload = {"q": query}

    async with aiohttp.ClientSession() as session:
        async with session.post(SERPER_URL, headers=headers, json=payload) as response:
            if response.status != 200:
                text = await response.text()
                raise Exception(f"❌ Serper API failed ({response.status}): {text}")
            return await response.json()


# ---------------------------
# Step 2: Format results
# ---------------------------
def format_results(data):
    results = data.get("organic", [])
    formatted = []
    for r in results[:5]:
        formatted.append({
            "title": r.get("title"),
            "snippet": r.get("snippet"),
            "link": r.get("link")
        })
    return formatted


# ---------------------------
# Step 3: Ask Ollama via LangChain
# ---------------------------
async def ask_ollama(query, search_results):
    sources_text = "\n\n".join(
        [f"{i+1}. {item['title']}\n{item['snippet']}\nLink: {item['link']}"
         for i, item in enumerate(search_results)]
    )

    template = """
You are a factual AI assistant.

User's Question: "{query}"

Top Search Results:
{sources}

RULES:
- Use ONLY the information from the search results above.
- If the answer is not clearly stated in the sources, respond exactly with: "I could not find the answer in the available sources."
- Do not guess or make up details.
- If multiple sources mention different facts, choose the one most frequently mentioned.
- Keep the answer short and factual.

Final Answer:
"""
    prompt = PromptTemplate(template=template, input_variables=["query", "sources"])

    llm = ChatOllama(model=OLLAMA_MODEL_NAME, temperature=0)
    chain = LLMChain(llm=llm, prompt=prompt)

    response = chain.run(query=query, sources=sources_text)
    return remove_think_tags(response)


# ---------------------------
# Flask Routes
# ---------------------------
@app.route("/", methods=["GET", "POST"])
def home():
    answer = None
    sources = []
    query = None
    error = None

    if request.method == "POST":
        query = request.form.get("query")
        if query:
            try:
                # Use asyncio.run safely
                results = asyncio.run(fetch_search_results(query))
                sources = format_results(results)
                if sources:
                    answer = asyncio.run(ask_ollama(query, sources))
                else:
                    error = "No search results found. Try a different query."
            except Exception as e:
                error = str(e)

    return render_template("index.html", answer=answer, sources=sources, query=query, error=error)


if __name__ == "__main__":
    app.run(debug=True)
