# perfhub-ai-backend

> **Archived code.** This was the first, standalone backend of [PerfHub](https://github.com/SuleymanKilincc/perfhub-ai). The chat assistant's backend now lives in [`perfhub-ai/backend`](https://github.com/SuleymanKilincc/perfhub-ai/tree/main/backend), and the frame-rate predictions on [perfhub.suleymankilinc.com](https://perfhub.suleymankilinc.com) run in the browser with no server. Kept here for the history.

A small FastAPI proxy that sat between the PerfHub desktop app and Google's Gemini API, so the API key stayed on the server and not in the app.

## Endpoints

| Method | Path | What it does |
|---|---|---|
| `POST` | `/api/analyze` | Sends one CPU or GPU name to Gemini and returns its analysis |
| `POST` | `/api/chat` | Sends a chat message to the PerfHub assistant persona |

Both call `gemini-2.5-flash` with a shared system instruction that defines the assistant's persona.

## Run

Needs Python 3.10 or later and a Gemini API key.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
echo "GEMINI_API_KEY=your-key" > .env
uvicorn main:app --reload
```

## Known limits

- CORS allows every origin, which was fine for a local desktop app but not for a public server.
- There is no rate limiting, so anyone who can reach the server can spend the API key's quota.

## License

MIT, see [LICENSE](LICENSE).
