"""Démo : réponse du modèle de base et du modèle fine-tuné côte à côte."""
import argparse

import gradio as gr
from peft import PeftModel

import config
from common import generate, load_model, load_tokenizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=config.MODEL_NAME)
    parser.add_argument("--adapter", default=config.ADAPTER_DIR)
    args = parser.parse_args()

    tok = load_tokenizer(args.model)
    model = PeftModel.from_pretrained(load_model(args.model), args.adapter)
    model.eval()

    def answer(question):
        if not question.strip():
            return "", ""
        messages = [{"role": "user", "content": question}]
        with model.disable_adapter():
            base = generate(model, tok, messages)
        return base, generate(model, tok, messages)

    with gr.Blocks(title="Darija LLM") as demo:
        gr.Markdown("# Darija LLM : avant et après fine-tuning")
        question = gr.Textbox(label="Votre question (darija, arabe ou lettres latines)", lines=2)
        button = gr.Button("Répondre", variant="primary")
        with gr.Row():
            base = gr.Textbox(label="Modèle de base", lines=8)
            tuned = gr.Textbox(label="Modèle fine-tuné", lines=8)
        button.click(answer, question, [base, tuned], concurrency_limit=1)
    demo.launch()


if __name__ == "__main__":
    main()
