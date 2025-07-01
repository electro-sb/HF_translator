from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM
import gradio as gr

model_name="facebook/nllb-200-distilled-600M"
tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)


pipe = pipeline(task="translation", model=model, tokenizer=tokenizer)

languages = {
    "English": "eng_Latn",
    "French": "fra_Latn",
    #"Spanish": "spa_Latn",
    "German": "deu_Latn",
    "Bengali": "ben_Beng",
    "Hindi": "hin_Deva",
    "Gujarati": "guj_Gujr",
    "Marathi": "mar_Deva",
}


def translate_text(text, src_lang:str, tgt_lang:str, top_k:int, top_p:float)->str:
    result = pipe(text, src_lang=languages[src_lang], tgt_lang=languages[tgt_lang],
    top_k=top_k,
    top_p=top_p,
    do_sample=True,
    min_length=1,
    max_length=len(text.split(" "))+100)
    return result[0]['translation_text']
    

gr.close_all()
with gr.Blocks() as interface:
    gr.Markdown("### Text Translation using NLLB-200")
    with gr.Row():
        src_lang_radio = gr.Radio(list(languages.keys()), label="Select Source Language", value="English")
    with gr.Row():    
        tgt_lang_radio = gr.Radio(list(languages.keys()), label="Select Target Language", value="French")

    with gr.Row():
        text_input = gr.Textbox(lines=5, label="Enter Text")
        output_box = gr.Textbox(lines=3, label="Generated Translation")

    with gr.Row():
        clear_button = gr.ClearButton()
        translate_button = gr.Button("Translate", variant="primary")

    with gr.Accordion("Advanced Model Settings",open=False):
        top_k_slider = gr.Slider(10, 100, value=50, step=5, label="Top-K")
        top_p_slider = gr.Slider(0.1, 1.0, value=0.95, step=0.05, label="Top-P")
    
    translate_button.click(fn=translate_text,
        inputs=[text_input, src_lang_radio, tgt_lang_radio, top_k_slider, top_p_slider],
        outputs=output_box,
    )
    clear_button.click(fn=lambda: ["",""],
                        inputs=[],
                        outputs=[text_input, output_box])

interface.launch(share=True)
