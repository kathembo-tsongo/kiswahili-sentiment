"""
Gradio demo: "Hisia" - Kiswahili sentiment analyser.

Practical use case: an organisation (e.g. a utility, bank, county government or
telecom) pastes customer tweets/comments in Kiswahili and instantly sees whether they
are negative, neutral or positive, so complaints can be prioritised.

Usage:
    python app.py                  # best local model, or kathembo-tsongo/afroxlmr-swahili-sentiment from the Hub
    MODEL_PATH=models/afroxlmr_base python app.py      # any other local model or Hub id
    python app.py --share                            # public link (useful on Colab)
"""
import os
import sys
from pathlib import Path

import gradio as gr
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent / "src"))
from predict import SentimentClassifier, default_model  # noqa: E402

MODEL_PATH = os.environ.get("MODEL_PATH") or default_model()
clf = SentimentClassifier(MODEL_PATH)

EXAMPLES = [
    "Asante sana kwa huduma nzuri, nimefurahi sana",
    "Umeme umekatika tena leo, hii ni aibu kubwa kwa kampuni",
    "Mkutano wa wananchi utafanyika kesho saa tatu asubuhi",
    "Nimesubiri mwezi mzima na bado sijapata msaada wowote",
    "Hongera timu yetu kwa ushindi mkubwa jana!",
]


def analyse_one(text: str):
    if not text or not text.strip():
        return {}
    return clf.predict([text])[0]["scores"]


def analyse_batch(text_block: str):
    lines = [l.strip() for l in (text_block or "").splitlines() if l.strip()]
    if not lines:
        return pd.DataFrame(columns=["text", "sentiment", "confidence"]), None
    results = clf.predict(lines)
    df = pd.DataFrame([{"text": r["text"], "sentiment": r["label"],
                        "confidence": round(max(r["scores"].values()), 3)} for r in results])
    summary = df["sentiment"].value_counts().rename_axis("sentiment").reset_index(name="count")
    return df, summary


with gr.Blocks(title="Hisia - Kiswahili Sentiment Analyser") as demo:
    gr.Markdown(
        "# Hisia: Kiswahili Sentiment Analyser\n"
        "Fine-tuned **AfroXLMR** model on the AfriSenti Swahili tweets dataset. "
        "Classifies Kiswahili text as **negative**, **neutral** or **positive**."
    )
    with gr.Tab("Single message"):
        inp = gr.Textbox(label="Kiswahili text", lines=3, placeholder="Andika ujumbe hapa...")
        out = gr.Label(label="Sentiment", num_top_classes=3)
        gr.Button("Analyse", variant="primary").click(analyse_one, inp, out)
        gr.Examples(EXAMPLES, inp)
    with gr.Tab("Batch (customer feedback)"):
        batch_in = gr.Textbox(label="One message per line", lines=8)
        batch_btn = gr.Button("Analyse all", variant="primary")
        batch_table = gr.Dataframe(label="Predictions")
        batch_plot = gr.BarPlot(x="sentiment", y="count", title="Sentiment summary")
        batch_btn.click(analyse_batch, batch_in, [batch_table, batch_plot])

if __name__ == "__main__":
    demo.launch(share="--share" in sys.argv)
