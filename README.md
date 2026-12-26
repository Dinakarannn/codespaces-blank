# PDF Notes Assistant

A small Express app that extracts text from uploaded PDFs, finds relevant chunks with embeddings, and asks Groq to answer questions using those chunks.

## Run locally

1. Install dependencies:
   ```bash
   npm install
   ```
2. Create `.env`:
   ```dotenv
   GROQ_API_KEY=your_groq_api_key
   PORT=3000
   ```
3. Start the server:
   ```bash
   node --env-file=.env server.js
   ```
4. Open `http://localhost:3000`.

The Hugging Face embedding model is downloaded on first use. `.env` is intentionally excluded from Git.
