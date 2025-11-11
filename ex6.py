
import ollama

# Simple medical knowledge base
kb = {
    "cold": {
        "keywords": ["sneeze", "runny nose", "congestion", "cough"],
        "advice": "Possible common cold. Drink warm fluids and rest.",
        "severity": "Mild"
    },
    "flu": {
        "keywords": ["fever", "chills", "body ache", "fatigue"],
        "advice": "Possible flu. Rest, stay hydrated, monitor temperature.",
        "severity": "Moderate"
    },
    "migraine": {
        "keywords": ["headache", "nausea", "light", "sound"],
        "advice": "Possible migraine. Rest in dark room, light meals.",
        "severity": "Moderate"
    },
    "emergency": {
        "keywords": ["chest pain", "shortness of breath", "unconscious"],
        "advice": "Severe emergency. Seek immediate medical attention.",
        "severity": "Severe"
    }
}

memory = []   # store conversation history

def check_kb(symptoms):
    s = symptoms.lower()
    for name, data in kb.items():
        if any(k in s for k in data["keywords"]):
            return f"{data['advice']} (Severity: {data['severity']})"
    return None

def ask_llm(symptoms):
    prompt = f"""
You are a medical assistant.
Give possible causes, home care advice, severity, and a disclaimer.
Symptoms: {symptoms}
"""
    res = ollama.chat(
        model="qwen2.5:0.5b",
        messages=[{"role": "user", "content": prompt}]
    )
    return res["message"]["content"]

def medical_assistant(symptoms):
    kb_ans = check_kb(symptoms)
    reply = kb_ans if kb_ans else ask_llm(symptoms)

    # Add memory
    memory.append(f"User: {symptoms}\nAssistant: {reply}\n")
    return reply

def export_report():
    with open("health_report.txt", "w") as f:
        f.write("\n".join(memory))
    return "Report saved as health_report.txt"

# Interactive usage
if __name__ == "__main__":
    print("AI Medical Assistant (type 'export' to save report, 'exit' to quit)\n")

    while True:
        s = input("Enter symptoms: ")

        if s.lower() == "exit":
            print("Goodbye.")
            break

        if s.lower() == "export":
            print(export_report())
            continue

        print("\nAssistant:", medical_assistant(s), "\n")
