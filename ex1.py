import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
from transformers import pipeline
import ollama

# -------------------------------------------------------------
# LOAD DATASETS
# -------------------------------------------------------------
products = pd.read_csv("products.csv")
faq = pd.read_csv("faq.csv")
reviews = pd.read_csv("reviews.csv")

# Fix ALL missing values (prevents TF-IDF errors)
products = products.fillna("")
faq = faq.fillna("")
reviews = reviews.fillna("")

# Ensure description is string
products["description"] = products["description"].astype(str)

# -------------------------------------------------------------
# LOAD MODELS
# -------------------------------------------------------------
embed = SentenceTransformer("all-MiniLM-L6-v2")
sentiment = pipeline("sentiment-analysis")

faq_emb = embed.encode(faq['question'].tolist())

# TF-IDF for product descriptions
tfidf = TfidfVectorizer(stop_words='english')
prod_tfidf = tfidf.fit_transform(products["description"])

def chatbot(query):

    q_emb = embed.encode([query])
    sims = cosine_similarity(q_emb, faq_emb)[0]

    best = sims.max()
    idx = sims.argmax()

    if best > 0.60:
        return faq.iloc[idx]["answer"]

    if "review" in query.lower():
        all_text = " ".join(reviews["review_text"].tolist())
        label = sentiment(all_text)[0]["label"]
        return f"Overall Product Review Sentiment: {label}"

    prompt = [
        {"role": "system", "content": "You are an e-commerce helper."},
        {"role": "user", "content": query}
    ]

    try:
        reply = ollama.chat(
            model="qwen:0.5b",   # qwen2.5:0.5b will NOT work
            messages=prompt
        )
        return reply["message"]["content"]

    except Exception as e:
        return f"Error communicating with Ollama: {e}"


print("E-Commerce Chatbot Ready (type exit to quit)\n")

while True:
    q = input("You: ")
    if q.lower() == "exit":
        break
    print("Bot:", chatbot(q))
