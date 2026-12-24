"""Локальное демо дня 7. Запуск из терминала: python app.py"""

from pathlib import Path

import gradio as gr
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


MODEL_DIR = Path(__file__).parent / "fine_tuned_model"
tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
model_ft = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR, local_files_only=True)
model_ft.eval()
labels = {"negative": "Отрицательный", "positive": "Положительный"}


def predict_sentiment(text):
    """Определяем тональность и показываем вероятности двух классов."""
    if not text or not text.strip():
        return "Введите отзыв на английском языке."

    inputs = tokenizer(text.strip(), return_tensors="pt", truncation=True, max_length=128)
    with torch.no_grad():
        logits = model_ft(**inputs).logits
        probabilities = torch.softmax(logits, dim=1)[0]

    names = model_ft.config.id2label
    predicted = names[probabilities.argmax().item()]
    result = f"<h2>{labels[predicted]} отзыв</h2>"
    for i, probability in enumerate(probabilities.tolist()):
        name = names[i]
        result += f"""
        <div class="score"><span>{labels[name]}</span><b>{probability:.2%}</b></div>
        <div class="track"><div class="{name}" style="width:{probability:.4%}"></div></div>
        """
    return result


css = """
.gradio-container {max-width: 880px !important; margin: auto; padding-top: 5vh !important}
#intro {margin-bottom: 12px}
#intro small {letter-spacing: .12em; font-weight: 600; opacity: .75}
#intro h1 {margin: 8px 0; font-size: clamp(24px, 4vw, 36px); line-height: 1.15}
#result {padding: 20px; border-radius: 14px; background: var(--block-background-fill);
         border: 1px solid var(--border-color-primary)}
#result h2 {font-size: 21px; margin: 0 0 12px}
.score {display: flex; justify-content: space-between; margin: 16px 0 5px}
.score b {font-variant-numeric: tabular-nums}
.track {height: 9px; border-radius: 6px; background: #8992a526; overflow: hidden}
.negative {height: 100%; background: #db7750}
.positive {height: 100%; background: #139b84}
"""

with gr.Blocks(title="Тональность киноотзыва", analytics_enabled=False) as demo:
    gr.HTML("""
    <header id="intro">
      <small>DISTILBERT &nbsp; / &nbsp; IMDb</small>
      <h1>Тональность киноотзыва</h1>
      <p>Введите отзыв на английском. Модель выберет один из двух классов.</p>
    </header>
    """)
    with gr.Row():
        with gr.Column():
            review = gr.Textbox(
                label="Отзыв о фильме", lines=5, max_lines=10,
                placeholder="The movie was absolutely fantastic!",
            )
            analyze = gr.Button("Определить тональность", variant="primary")
        with gr.Column():
            result = gr.HTML(
                "<h2>Прогноз модели</h2>Здесь появятся вероятности обоих классов.",
                elem_id="result",
            )
    analyze.click(predict_sentiment, inputs=review, outputs=result, api_name="predict")
    gr.Examples(
        examples=[
            "This movie was absolutely fantastic!",
            "Terrible, waste of my time.",
            "It was okay, nothing special.",
        ],
        inputs=review, label="Попробуйте на примерах", cache_examples=False,
    )
    gr.Markdown("Модель учитывает до 128 токенов, включая служебные. "
                "Если оценки близки к 50%, выбор между классами неуверенный.")


if __name__ == "__main__":
    demo.launch(
        server_name="127.0.0.1", server_port=7860, share=False, footer_links=[],
        theme=gr.themes.Soft(primary_hue="teal", font=["system-ui", "sans-serif"]),
        css=css,
    )
