import 'dotenv/config';
import express from 'express';
import cors from 'cors';
import { CohereClient } from 'cohere-ai';
import fs from 'fs/promises';
import fsSync from 'fs';
import path from 'path';

const app = express();
app.use(cors());
app.use(express.json());

// Cohere client
const cohere = new CohereClient({
  token: process.env.COHERE_API_KEY
});

// Cache file for embeddings
const EMBEDDINGS_FILE = './documents/embeddings.json';

// ----- Similarity helpers -----
function cosineSimilarity(vecA, vecB) {
  const dot = vecA.reduce((sum, a, i) => sum + a * vecB[i], 0);
  const magA = Math.sqrt(vecA.reduce((s, a) => s + a * a, 0));
  const magB = Math.sqrt(vecB.reduce((s, b) => s + b * b, 0));
  return dot / (magA * magB || 1);
}

function getTopKDocuments(queryEmbedding, documents, k = 5) {
  const sims = documents.map(doc => ({
    doc,
    score: cosineSimilarity(queryEmbedding, doc.embedding)
  }));
  sims.sort((a, b) => b.score - a.score);
  return sims.slice(0, k).map(s => s.doc);
}

// Ensure /documents exists
if (!fsSync.existsSync('./documents')) {
  fsSync.mkdirSync('./documents', { recursive: true });
}

// ----- Load IT/CS documents -----
async function loadDocuments() {
  const files = [
    './documents/track_details.json',
    './documents/tracks.json',
    './documents/standards_protocols.json',
    './documents/tools_stacks.json',
    './documents/cs_domains.json'
  ];

  const documents = [];

  for (const file of files) {
    try {
      const content = await fs.readFile(file, 'utf-8');
      const json = JSON.parse(content);

      if (file.includes('tracks.json')) {
        json.forEach(track => {
          const extraTopics = Array.isArray(track.topics)
            ? ` Topics: ${track.topics.join(', ')}`
            : '';
          documents.push({
            id: `tracks_${track.name}`,
            data: {
              title: track.name,
              snippet: `${track.product_line || ''}${extraTopics}`.slice(0, 8000)
            }
          });
        });
      } else if (file.includes('track_details.json')) {
        json.forEach(track => {
          const detailsSnippet = Array.isArray(track.details)
            ? track.details.map(d => d.body).join(' ')
            : '';
          const outcomesSnippet = Array.isArray(track.outcomes)
            ? ` Outcomes: ${track.outcomes.join(', ')}`
            : '';
          documents.push({
            id: `track_details_${track.name}`,
            data: {
              title: track.name,
              snippet: `${track.description || ''} ${detailsSnippet}${outcomesSnippet}`.slice(0, 8000)
            }
          });
        });
      } else if (
        file.includes('cs_domains.json') ||
        file.includes('standards_protocols.json') ||
        file.includes('tools_stacks.json')
      ) {
        json.forEach(item => {
          documents.push({
            id: `${path.basename(file, '.json')}_${item.title}`,
            data: {
              title: item.title || '',
              snippet: (item.body || '').slice(0, 8000)
            }
          });
        });
      }
    } catch (err) {
      if (err.code === 'ENOENT') {
        console.warn(`Skipped missing file: ${file}`);
      } else {
        console.error(`Error reading ${file}:`, err);
      }
    }
  }

  console.log(`Loaded ${documents.length} documents`);
  return documents;
}

// Sleep helper to avoid rate limits during embedding
function sleep(ms) { return new Promise(r => setTimeout(r, ms)); }

// Embed documents in batches
async function embedDocumentsInBatches(documents, batchSize = 96) {
  if (!documents.length) return [];
  const all = [];
  const total = Math.ceil(documents.length / batchSize);

  for (let i = 0; i < documents.length; i += batchSize) {
    const batch = documents.slice(i, i + batchSize);
    console.log(`Embedding batch ${i / batchSize + 1} of ${total}...`);

    const resp = await cohere.embed({
      texts: batch.map(d => `${d.data.title}. ${d.data.snippet}`),
      model: 'embed-multilingual-v3.0',
      input_type: 'search_document'
    });

    all.push(...resp.embeddings);
    await sleep(10000);
  }
  return all;
}

// Save/load cached embeddings
async function saveEmbeddingsToFile(documents) {
  const data = documents.map(d => ({
    id: d.id,
    title: d.data.title,
    snippet: d.data.snippet,
    embedding: d.embedding
  }));
  await fs.writeFile(EMBEDDINGS_FILE, JSON.stringify(data, null, 2), 'utf-8');
  console.log(`Embeddings saved to ${EMBEDDINGS_FILE}`);
}

async function loadEmbeddingsFromFile() {
  try {
    const content = await fs.readFile(EMBEDDINGS_FILE, 'utf-8');
    const arr = JSON.parse(content);
    console.log(`Loaded ${arr.length} embeddings from ${EMBEDDINGS_FILE}`);
    return arr.map(x => ({
      id: x.id,
      data: { title: x.title, snippet: x.snippet },
      embedding: x.embedding
    }));
  } catch {
    console.warn('No existing embeddings file found. Will compute embeddings.');
    return null;
  }
}

let cachedDocuments = [];

// Init on boot
async function initializeDocuments() {
  cachedDocuments = await loadEmbeddingsFromFile();
  if (!cachedDocuments) {
    const docs = await loadDocuments();
    if (!docs.length) {
      console.warn('No documents found. Will answer without grounding until docs are added.');
      cachedDocuments = [];
      return;
    }
    console.log('Embedding documents...');
    const embeddings = await embedDocumentsInBatches(docs);
    embeddings.forEach((e, i) => { docs[i].embedding = e; });
    await saveEmbeddingsToFile(docs);
    cachedDocuments = docs;
    console.log('Embeddings ready.');
  }
}
initializeDocuments();

// Health/stats
app.get('/', (_req, res) => res.send('Chatbot API is up'));
app.get('/stats', (_req, res) => res.json({ documents: cachedDocuments.length || 0 }));

// Grounded chat
app.post('/generate', async (req, res) => {
  const { prompt } = req.body;
  if (!prompt) return res.status(400).json({ error: 'Prompt is required' });

  try {
    // Query embedding should use 'search_query'
    const embedResponse = await cohere.embed({
      texts: [prompt],
      model: 'embed-multilingual-v3.0',
      input_type: 'search_query'
    });
    const queryEmbedding = embedResponse.embeddings[0];

    const topDocuments = cachedDocuments.length
      ? getTopKDocuments(queryEmbedding, cachedDocuments, 10)
      : [];

    const response = await cohere.chat({
      model: 'command-a-03-2025',
      message: prompt,
      documents: topDocuments.map(doc => ({
        text: `${doc.data.title}. ${doc.data.snippet}`
      })),
      preamble:
        'You are a professional, friendly IT & Computer Science expert. Prefer the provided documents for answers. If you must go beyond them, stay strictly within IT/CS (algorithms, systems, networks, databases, security, software engineering, AI/ML). Provide clear, concise, and practical explanations for students and developers.',
      temperature: 0.3
    });

    res.json({
      text: response.text,
      citations: response.citations ?? []
    });
  } catch (err) {
    console.error('Error communicating with Cohere API:', err);
    res.status(500).json({ error: 'Cohere request failed' });
  }
});

// Demo itinerary endpoint repurposed for study plans
app.post('/holiday', async (req, res) => {
  const { userInput } = req.body;
  try {
    const response = await cohere.chat({
      model: 'command-a-03-2025',
      message: `Create a day-by-day IT/CS study itinerary based on: "${userInput}". Include topics and quick practice tasks.`,
      temperature: 0.7,
      max_tokens: 1000
    });
    res.json({ itinerary: response.text });
  } catch (err) {
    console.error('Error:', err);
    res.status(500).json({ error: 'Failed to generate itinerary' });
  }
});

// Use Render's port
const PORT = process.env.PORT || 5000;
app.listen(PORT, () => {
  console.log(`Listening on http://localhost:${PORT}`);
});
