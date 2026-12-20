from fastapi import FastAPI, Request
from pydantic import BaseModel
from fastapi.templating import Jinja2Templates
from transformers import T5Tokenizer, T5ForConditionalGeneration
import torch
import re

# Initialize the FastAPI app
app = FastAPI(
    title="T5 Text Generation APP",
    description="Text Summarization using T5 model",
    version="1.0",
)

# Load the model and tokenizer from Hugging Face Hub
MODEL_NAME = "Riad07/text-summarizer-t5"

tokenizer = T5Tokenizer.from_pretrained(MODEL_NAME)
model = T5ForConditionalGeneration.from_pretrained(MODEL_NAME)

# Device configuration
if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

model.to(device)
model.eval()

# Set up Jinja2 templates
templates = Jinja2Templates(directory=".")

# Input schema for dialogue
class DialogueInput(BaseModel):
    dialogue: str


def clean_data(text):
    text = str(text)
    text = re.sub(r"\\r\\n", " ", text)  # Lines
    text = re.sub(r"\\s+", " ", text)  # Spaces
    text = re.sub(r"<.*?>", " ", text)  # HTML tags
    return text.strip().lower()


def summarize_dialogue(dialogue: str) -> str:
    dialogue = clean_data(dialogue)

    # Tokenize
    inputs = tokenizer(
        dialogue,
        padding="max_length",
        max_length=512,
        truncation=True,
        return_tensors="pt",
    ).to(device)

    # Generate summary
    with torch.inference_mode():
        targets = model.generate(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            max_length=150,
            num_beams=4,
            repetition_penalty=2.5,
            length_penalty=1.0,
            early_stopping=True,
        )

    return tokenizer.decode(targets[0], skip_special_tokens=True)


# API endpoint for summarization
@app.post("/summarize/")
async def summarize(dialogue_input: DialogueInput):
    summary = summarize_dialogue(dialogue_input.dialogue)
    return {"summary": summary}


@app.get("/")
async def home(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
    )
