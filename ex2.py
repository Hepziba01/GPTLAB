import gradio as gr
import ollama
import re
import json
from typing import Dict

def generate_blog(topic: str, tone: str, length: str, outline: str) -> str:
    # Clean length input (keep only numbers)
    length = re.sub(r"[^0-9]", "", length)
    if length == "":
        length = "300"

    # Construct prompt
    prompt = f"""
Write a blog post about "{topic}" in a {tone} tone,
around {length} words.

Use this outline:
{outline}

Make it well-structured, engaging, and plagiarism-free.
"""

    try:
        # Call local LLM
        response = ollama.chat(
            model="qwen:0.5b",
            messages=[{"role": "user", "content": prompt}]
        )

        # Extract text safely
        return json.dumps(response["message"]["content"], indent=2).strip("\"")

    except Exception as e:
        return f"Error connecting to Ollama: {e}"

# Gradio Interface
ui = gr.Interface(
    fn=generate_blog,
    inputs=[
        gr.Textbox(label="Blog Topic"),
        gr.Textbox(label="Writing Tone (e.g., Informative, Conversational)"),
        gr.Textbox(label="Length (words)"),
        gr.Textbox(label="Blog Outline", lines=5)
    ],
    outputs=gr.Textbox(label="Generated Blog", lines=20),
    title="AI-Powered Local Blog Content Generator"
)

ui.launch()
