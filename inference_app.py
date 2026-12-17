import torch
import gradio as gr
from PIL import Image
from unsloth import FastVisionModel
from transformers import TextStreamer

model, processor = FastVisionModel.from_pretrained(
    model_name = "gemma_3_lora",  # YOUR MODEL YOU USED FOR TRAINING
    load_in_4bit = True,  # Set to False for 16bit LoRA
)
FastVisionModel.for_inference(model)  # Enable for inference!




def predict(image, prompt, max_new_tokens, temperature):

    if image is None:
        return "Please upload an image."

    if not prompt.strip():
        prompt = "Describe this image in detail."

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "image"},
            ],
        },
    ]

    input_text = processor.apply_chat_template(
        messages,
        add_generation_prompt=True
    )

    inputs = processor(
        image,
        input_text,
        add_special_tokens=False,
        return_tensors="pt",
    ).to("cuda")

    # Generate
    outputs = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        use_cache=True,
        temperature=temperature,
        do_sample=True if temperature > 0 else False,
        top_p=0.95,
        top_k=64,
    )

    # Extract only newly generated tokens
    generated_ids = outputs[:, inputs["input_ids"].shape[1]:]

    # Decode token IDs into text
    response = processor.batch_decode(
        generated_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=True
    )[0]

    return response.strip()


# Gradio interface
demo = gr.Interface(
    fn=predict,
    inputs=[
        gr.Image(type="pil", label="Upload Image"),
        gr.Textbox(
            label="Prompt",
            placeholder="Describe the image...",
            lines=3
        ),
        gr.Slider(
            minimum=64,
            maximum=2048,
            value=512,
            step=64,
            label="Max New Tokens"
        ),
        gr.Slider(
            minimum=0,
            maximum=1,
            value=0.0,
            step=0.1,
            label="Temperature"
        )
    ],
    outputs=gr.Textbox(
        label="Model Response",
        lines=12
    ),
    title="Microscopy STEM ",
    description="Upload a STEM image and generate crystal structure.",
    flagging_mode="never"
)

demo.launch(
    server_name="0.0.0.0",
    server_port=7860,
    share=True
)
