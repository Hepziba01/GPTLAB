
import ollama

# Sample user profiles
user_profiles = [
    {"user": "Alice", "likes": ["Inception", "Interstellar", "The Matrix"]},
    {"user": "Bob", "likes": ["Pride and Prejudice", "Little Women", "Emma"]},
    {"user": "Charlie", "likes": ["Avengers", "Iron Man", "Spider-Man"]}
]

def build_prompt(user_name, custom_query=""):
    profile = next((u for u in user_profiles if u["user"].lower() == user_name.lower()), None)

    likes_text = ", ".join(profile["likes"]) if profile else "No past data."

    return f"""
You are a recommendation assistant.

User name: {user_name}
Past liked titles: {likes_text}

User query: {custom_query}

Suggest 5 new books or movies the user will probably enjoy.
"""

def recommend(user_name, query):
    prompt = build_prompt(user_name, query)

    response = ollama.chat(
        model="llama3",   # must pull using: ollama pull llama3
        messages=[
            {"role": "system", "content": "You recommend movies and books."},
            {"role": "user", "content": prompt}
        ]
    )
    return response["message"]["content"].strip()


# Test Example
if __name__ == "__main__":
    print(recommend("Alice", "I want more sci-fi movies"))


