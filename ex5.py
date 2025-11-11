
import gradio as gr
from PyPDF2 import PdfReader
from docx import Document
import ollama

def extract_text(file):
    name = file.name.lower()
    if name.endswith(".pdf"):
        reader = PdfReader(file.name)
        return "\n".join([p.extract_text() or "" for p in reader.pages])
    if name.endswith(".docx"):
        doc = Document(file.name)
        return "\n".join([p.text for p in doc.paragraphs])
    if name.endswith(".txt"):
        return file.read().decode("utf-8")
    return "Unsupported file type."

def call_llm(prompt):
    res = ollama.chat(
        model="qwen2.5:0.5b",     # or llama3
        messages=[{"role": "user", "content": prompt}]
    )
    return res["message"]["content"]

def analyze(file, question):
    text = extract_text(file)
    
    # Summary
    summary_prompt = f"Summarize this text clearly:\n{text}"
    summary = call_llm(summary_prompt)

    # Optional Q&A
    if question.strip():
        q_prompt = f"Text:\n{text}\n\nAnswer the question:\n{question}"
        answer = call_llm(q_prompt)
        return f"Summary:\n{summary}\n\nQ&A:\nQ: {question}\nA: {answer}"
    
    return f"Summary:\n{summary}"

ui = gr.Interface(
    fn=analyze,
    inputs=[
        gr.File(label="Upload PDF / DOCX / TXT"),
        gr.Textbox(label="Ask a Question (optional)")
    ],
    outputs=gr.Textbox(label="Summary + Q&A", lines=20),
    title="Simple AI Document Analyzer"
)

ui.launch()




