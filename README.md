# T5 Text Summarizer

A dialogue and text summarization application powered by a fine-tuned **T5 Transformer** model. The project includes a FastAPI web application, a trained model hosted on Hugging Face, and a public Gradio demo.

<p align="center">
  <a href="https://huggingface.co/spaces/Riad07/text-summarizer-demo">
    <strong>🚀 Try the Live Demo</strong>
  </a>
  &nbsp; | &nbsp;
  <a href="https://huggingface.co/Riad07/text-summarizer-t5">
    <strong>🤗 View the Model</strong>
  </a>
</p>

## Live Application

**Hugging Face Space:**  
https://huggingface.co/spaces/Riad07/text-summarizer-demo

The public demo uses Gradio with Hugging Face ZeroGPU. It loads the fine-tuned model from the Hugging Face Hub and provides an interface for submitting dialogue and viewing the generated summary.

> The free ZeroGPU service has usage limits. The Space may take some time to wake up after inactivity, and access to GPU inference depends on the account's available quota.

## Model

**Model repository:** [Riad07/text-summarizer-t5](https://huggingface.co/Riad07/text-summarizer-t5)

The model and tokenizer are loaded directly from the Hugging Face Hub:

```python
MODEL_NAME = "Riad07/text-summarizer-t5"

tokenizer = T5Tokenizer.from_pretrained(MODEL_NAME)
model = T5ForConditionalGeneration.from_pretrained(MODEL_NAME)
```

The trained model is hosted separately from this GitHub repository, so the large model weight file does not need to be committed to Git.

## Features

- Summarizes dialogues and conversational text.
- Uses a fine-tuned T5 encoder-decoder Transformer.
- Loads model weights and tokenizer from Hugging Face.
- Provides a browser-based interface.
- Includes a FastAPI endpoint for programmatic summarization.
- Includes a Gradio-based public demo.

## Tech Stack

- **Python**
- **PyTorch**
- **Hugging Face Transformers**
- **Hugging Face Hub**
- **FastAPI** and **Gradio**
- **HTML, CSS, and JavaScript**

## Run the FastAPI Application Locally

### 1. Clone the repository

```bash
git clone https://github.com/AH-Riad/Text-Summarizer.git
cd Text-Summarizer
```

### 2. Create and activate a virtual environment

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```powershell
python -m pip install fastapi uvicorn jinja2 transformers torch sentencepiece safetensors
```

### 4. Start the application

```powershell
python -m uvicorn app:app --reload
```

Open http://127.0.0.1:8000 in your browser.

The first launch downloads the model from Hugging Face and may take longer depending on your internet connection.

## API Usage

The FastAPI application exposes the following endpoint:

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Serves the web interface |
| `POST` | `/summarize/` | Generates a summary from a dialogue |

### Example request

```bash
curl -X POST "http://127.0.0.1:8000/summarize/" \
  -H "Content-Type: application/json" \
  -d '{"dialogue":"Sarah: Are we meeting tomorrow? David: Yes, at 10 AM."}'
```

### Example response

```json
{
  "summary": "Sarah and David will meet tomorrow at 10 AM."
}
```

## Generation Settings

The FastAPI application currently uses these generation settings:

| Parameter | Value |
|---|---:|
| Maximum input length | 512 tokens |
| Maximum summary length | 150 tokens |
| Beam search | 4 beams |
| Repetition penalty | 2.5 |
| Length penalty | 1.0 |

## Repository Structure

```
Text-Summarizer/
├── app.py
├── index.html
├── Text_Summarizer.ipynb
├── RAG_Pipeline.ipynb
├── samsum-train.csv
├── samsum-validation.csv
├── samsum-test.csv
└── .gitignore
```

The Gradio deployment is maintained separately in the [Hugging Face Space repository](https://huggingface.co/spaces/Riad07/text-summarizer-demo).

## Acknowledgements

- [Hugging Face Transformers](https://huggingface.co/docs/transformers)
- [PyTorch](https://pytorch.org/)
- [SAMSum dataset](https://huggingface.co/datasets/Samsung/samsum)

---

**Live Demo:** [Text Summarizer on Hugging Face](https://huggingface.co/spaces/Riad07/text-summarizer-demo)  
**Model:** [Riad07/text-summarizer-t5](https://huggingface.co/Riad07/text-summarizer-t5)
