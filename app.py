import gradio as gr

css = """
body {
    background-color: #0b1220;
}
.gradio-container {
    font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
    color: #e5e7eb;
}
textarea {
    border-radius: 10px !important;
    border: 1px solid #374151 !important;
    background-color: #1f2937 !important;
    color: #e5e7eb !important;
}
button {
    border-radius: 10px !important;
    padding: 12px !important;
    font-weight: 500;
    background-color: #f97316 !important;
    color: white !important;
}
button:hover {
    background-color: #ea580c !important;
}
.card {
    background: #111827;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #374151;
    margin-top: 20px;
}
.muted {
    color: #9ca3af;
    font-size: 12px;
}
.output-box {
    background: #111827;
}
footer {visibility: hidden;}
"""

from pipeline import run_pipeline


def process_text(input_text):
    result = run_pipeline(input_text)
    mitigated_text = result["mitigation"]["mitigated_text"]
    original_text = result["mitigation"]["original_text"]
    evaluation = result["evaluation"]

    sep = "--------------------------------"
    blocks = []
    for row in evaluation:
        blocks.append(
            f"{sep}\n"
            f"Sentence: {row['original_sentence']}\n"
            f"Before: {row['toxicity_before']:.4f}\n"
            f"After: {row['toxicity_after']:.4f}\n"
            f"Similarity: {row['semantic_similarity']:.4f}\n"
            f"Status: {row['status']}"
        )
    evaluation_str = "\n" + "\n\n\n".join(blocks)

    total_sentences = len(evaluation)
    toxic_sentences = sum(1 for r in evaluation if r["status"] == "BLURRED")
    clean_sentences = sum(1 for r in evaluation if r["status"] == "KEPT")
    summary = f"{toxic_sentences}/{total_sentences} flagged • {clean_sentences} clean"

    return summary, original_text, mitigated_text, evaluation_str


with gr.Blocks(css=css) as demo:

    gr.HTML("""
        <div style='text-align:center; margin-top:30px;'>
            <div style='font-size:26px; font-weight:600;'>Toxicity Detection System</div>
            <div style='color:#9ca3af; margin-top:4px;'>Detect and sanitize toxic sentences</div>
        </div>
    """)

    with gr.Group(elem_classes="card"):
        gr.HTML("<div class='muted'>Input</div>")
        input_text = gr.Textbox(
            lines=8,
            placeholder="Paste or type your text here…",
            show_label=False
        )
        submit_btn = gr.Button("Analyze Text")

    with gr.Group(elem_classes="card"):
        gr.HTML("<div class='muted'>Summary</div>")
        summary_out = gr.Textbox(lines=1, show_label=False, interactive=False)

        gr.HTML("<div class='muted'>Original</div>")
        original_out = gr.Textbox(lines=4, show_label=False, interactive=False)

        gr.HTML("<div class='muted'>Sanitized Output</div>")
        mitigated_out = gr.Textbox(lines=4, show_label=False, interactive=False, elem_classes="output-box")

        gr.HTML("<div class='muted'>Analysis</div>")
        evaluation_out = gr.Textbox(lines=8, show_label=False, interactive=False)

    submit_btn.click(
        fn=process_text,
        inputs=input_text,
        outputs=[summary_out, original_out, mitigated_out, evaluation_out],
    )

if __name__ == "__main__":
    demo.launch()
