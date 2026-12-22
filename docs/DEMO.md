# Demo and Screenshot Guide

Use a local llama.cpp server and the API commands in the README. Do not use placeholder images: capture the following screens from a real run.

## Suggested walkthrough

1. Start llama.cpp with a local `.gguf` model on port `8081`.
2. Start the FastAPI application with `uvicorn main:app --host 127.0.0.1 --port 8000`.
3. Open `http://127.0.0.1:8000/docs` and capture the visible `POST /rag` operation.
4. Run the PowerShell example from the README and capture the formatted JSON response. Choose a question related to the sample documents so the response includes `answer` and `sources`.
5. Optional: run an unrelated query and capture the `I dont know` fallback response.

## Recommended portfolio assets

- `docs/images/openapi-rag.png`: FastAPI documentation page with the `/rag` endpoint expanded.
- `docs/images/rag-response.png`: Terminal or API client response showing source metadata.
- `docs/images/local-stack.png`: Two terminals showing llama.cpp and FastAPI running locally.

Before publishing, ensure screenshots do not reveal absolute personal paths, access tokens, model download credentials, or unrelated terminal history.
