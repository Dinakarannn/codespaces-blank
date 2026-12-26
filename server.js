import crypto from 'node:crypto';
import path from 'node:path';
import express from 'express';
import multer from 'multer';
import { getDocumentProxy, extractText } from 'unpdf';
import { pipeline } from '@huggingface/transformers';
import Groq from 'groq-sdk';

const GROQ_API_KEY = process.env.GROQ_API_KEY;
const PORT = process.env.PORT || 3000;

let embedder = null;
async function toNumbers(texts) {
  if (!embedder) embedder = await pipeline('feature-extraction', 'Xenova/all-MiniLM-L6-v2');
  const numbers = [];
  for (let i = 0; i < texts.length; i += 32) {
    const output = await embedder(texts.slice(i, i + 32), { pooling: 'mean', normalize: true });
    numbers.push(...output.tolist());
  }
  return numbers;
}

function distance(a, b) {
  let dot = 0;
  for (let i = 0; i < a.length; i++) dot += a[i] * b[i];
  return 1 - dot;
}

const prepared = new Map();

async function prepare(pdfBytes) {
  const pdf = await getDocumentProxy(new Uint8Array(pdfBytes));
  const { totalPages, text } = await extractText(pdf, { mergePages: true });
  const [size, step] = text.length < 3000 ? [100, 80] : [1000, 800];
  const chunks = [];
  for (let i = 0; i < text.length; i += step) chunks.push(text.slice(i, i + size));
  const vectors = chunks.length ? await toNumbers(chunks) : [];
  const store = chunks.map((chunk, i) => ({ id: i, text: chunk, numbers: vectors[i] }));
  return { pages: totalPages, characters: text.length, chunks, store };
}

async function ask(question, store) {
  const [questionNumbers] = await toNumbers([question]);
  const found = store
    .map((item) => ({ text: item.text, distance: distance(questionNumbers, item.numbers) }))
    .sort((a, b) => a.distance - b.distance)
    .slice(0, 3);
  const picked = found.slice(0, 2).map((f) => f.text);
  const prompt = `Answer ONLY using these notes.
If the answer is not in the notes, say "Not in your notes."

Notes:
${picked.join('\n\n')}

Question: ${question}`;

  try {
    const ai = new Groq({ apiKey: GROQ_API_KEY });
    const response = await ai.chat.completions.create({
      model: 'openai/gpt-oss-20b',
      messages: [{ role: 'user', content: prompt }],
    });
    return { question, answer: response.choices[0].message.content, error: false, found };
  } catch {
    return {
      question,
      answer: "Couldn't reach the AI. Check that GROQ_API_KEY is set correctly in your .env file.",
      error: true,
      found,
    };
  }
}

const app = express();
const upload = multer({ storage: multer.memoryStorage(), limits: { fileSize: 20 * 1024 * 1024 } });
app.use(express.json());
app.use(express.static(path.join(import.meta.dirname, 'public')));

app.post('/api/upload', upload.single('pdf'), async (req, res) => {
  if (!req.file) return res.status(400).json({ message: 'Please choose a PDF file.' });
  try {
    const fileId = crypto.createHash('md5').update(req.file.buffer).digest('hex').slice(0, 16);
    if (!prepared.has(fileId)) {
      prepared.set(fileId, await prepare(req.file.buffer));
      if (prepared.size > 20) prepared.delete(prepared.keys().next().value);
    }
    const p = prepared.get(fileId);
    res.json({
      fileId,
      pages: p.pages,
      characters: p.characters,
      totalChunks: p.chunks.length,
      stored: p.store.length,
      chunks: p.chunks.slice(0, 50),
    });
  } catch {
    res.status(400).json({ message: "Couldn't read this file. Make sure it is a real PDF." });
  }
});

app.post('/api/ask', async (req, res) => {
  const p = prepared.get(req.body.fileId);
  if (!p) return res.status(400).json({ message: 'Please upload the PDF again.' });
  res.json(await ask(req.body.question, p.store));
});

app.listen(PORT, (error) => {
  if (error) {
    console.error(`Port ${PORT} is busy: the app is probably already running.`);
    process.exit(1);
  }
  console.log(`Open http://localhost:${PORT}`);
});