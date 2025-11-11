
import ollama

# Past examples
past_examples = [
    {"customer": "My order arrived damaged.", 
     "agent": "I’m sorry to hear that. I can send a replacement or refund."},

    {"customer": "I was charged twice for my subscription.", 
     "agent": "Thanks for contacting us. I have initiated a refund for the extra charge."},

    {"customer": "Tracking shows delivered but I did not get the package.", 
     "agent": "I’m sorry about that. I’ll contact the carrier and start a trace immediately."}
]

def build_prompt(query):
    examples = "\n\n".join(
        f"Customer: {e['customer']}\nAgent: {e['agent']}" 
        for e in past_examples
    )

    return f"""
You are a polite and professional customer support assistant.

Here are past examples:
{examples}

Now reply to this customer:

Customer: {query}

Reply:
"""

def suggest_reply(query):
    prompt = build_prompt(query)

    response = ollama.chat(
        model="llama3",   # make sure:  ollama pull llama3
        messages=[
            {"role": "system", "content": "You are a helpful customer support agent."},
            {"role": "user", "content": prompt}
        ]
    )
    return response["message"]["content"].strip()


# Example test
if __name__ == "__main__":
    q = "Hi, I ordered headphones but tracking says delivered and I can't find them."
    print("Customer:", q)
    print("Suggested Reply:", suggest_reply(q))


