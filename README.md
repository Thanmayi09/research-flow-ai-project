# research-flow-ai-project
# Research Flow AI

An advanced AI research assistant. You ask a question about research topics, and it answers using real papers, with a source for every claim.

## The problem it solves

- Reading many papers takes hours.
- Normal chatbots sound confident but can make things up (hallucination) and show no proof.
- This tool answers only from real papers and shows where each point came from.

## Core techniques

- **RAG (Retrieval-Augmented Generation):** find relevant text first, then let the AI answer using only that text.
- **Hybrid search:** keyword search (BM25) and meaning search (vectors) together.
- **Reranking:** a second model re-checks the top results and keeps the best 5-10.
- **Citations:** every claim links to the paper and page it came from.

## What makes it "advanced"

- **Query decomposition:** splits a complex question into sub-questions.
- **Citation verification:** checks that each claim is truly supported by its source.
- **Evaluation:** a test set of about 30 questions to measure accuracy.

## Tech stack

- Python, FastAPI
- Qdrant (or pgvector) for vector storage
- BGE embeddings and BGE reranker
- Streamlit or Next.js for the demo UI

## Data source

- arXiv papers (free API) plus user PDF uploads.

---

## Architecture

Two parts. They connect at hybrid search, which reads from the index built by the offline part.

```
OFFLINE (runs before questions, in the background)

  Sources  ->  Parse and chunk  ->  Embed  ->  Index
  arXiv +      By section           BGE        Qdrant +
  uploads                           vectors    BM25


ONLINE (runs live when a user asks a question)

  Question -> Decompose -> Hybrid search -> Rerank -> Generate -> Verify
  Chat UI     Sub-queries  BM25 + vectors   Cross-     LLM with    Check
                           + RRF            encoder    chunk IDs   citations
```

### Offline vs online

| | Offline | Online |
|---|---|---|
| When | Before questions | During questions |
| Job | Prepare and index papers | Find and answer |
| Speed need | Can be slow | Must be fast |

---

## Offline part (ingestion pipeline)

**What it is**
- Background setup that runs before any question is asked.
- Prepares papers so searching is fast later.
- Called "offline" because users never wait for it.

**1. Sources**
- **arXiv:** free website (arxiv.org) of research papers, with a free API to download them by code.
- **PDF uploads:** papers added by the user.

**2. Parse and chunk**
- Parse: extract clean text from the PDF.
- Chunk: split into small pieces, one section each (Introduction, Results, etc.).
- Keep metadata with each chunk: title, authors, page number. This is what makes citations possible.

**3. Embed**
- Convert each chunk into a list of numbers (an embedding) that captures its meaning.
- Similar meaning gives similar numbers ("car" is close to "automobile").
- Model used: BGE.

**4. Index**
- **Qdrant:** a vector database. It stores embeddings and finds chunks closest in meaning to a question.
- **BM25:** a keyword search method. It ranks chunks by exact word matches and gives rare words more weight.

**Why both (hybrid search)**
- Meaning search misses exact terms (names, codes like "GPT-4").
- Keyword search misses different words with the same meaning.
- Together they cover each other's weakness.

**Why this step exists**
- Reading every paper for every question is slow and expensive.
- Guessing from memory causes made-up answers.
- The index finds the few relevant chunks in milliseconds, so answers come from real text.

---

## Online part (query pipeline)

**What it is**
- The live part that runs when a user asks a question.
- Uses the index built by the offline part.

**1. Question**
- User types a question in the chat UI.
- Example: "What are the main methods to reduce hallucination in LLMs, and how do they compare?"

**2. Decompose**
- Splits a complex question into smaller sub-questions.
- Each sub-question is searched separately, so nothing is missed.

**3. Hybrid search**
- Runs BM25 (keywords) and vector search (meaning) at once.
- Merges both lists using RRF (Reciprocal Rank Fusion), which rewards chunks that rank high in both.
- Output: top ~50 candidate chunks.

**4. Rerank**
- A cross-encoder model reads the question and each chunk together and scores the match.
- Slower but more accurate than the first search, so it only runs on the top 50.
- Keeps the best 5-10 chunks.

**5. Generate**
- The LLM writes the answer using only those chunks.
- Each claim is tagged with a chunk ID, which maps back to the paper and page.

**6. Verify**
- Checks that each cited chunk truly supports its claim.
- Flags or removes claims without proof.

**Why each step exists**
- Decompose: complex questions need multiple searches.
- Hybrid search: catches both exact terms and meaning.
- Rerank: the first search is fast but rough, so rerank cleans it up.
- Generate from chunks only: prevents made-up answers.
- Verify: builds trust in the citations.

---

## 4-week build plan

**Week 1: Foundation**
- Pull ~200 arXiv papers on one topic using the arXiv API.
- Parse PDFs, split into section-aware chunks, store metadata.
- Set up the vector DB and store embeddings.
- Done when: you can search chunks by meaning.

**Week 2: Smart retrieval**
- Add BM25 keyword search next to vector search.
- Merge results with Reciprocal Rank Fusion.
- Add a cross-encoder reranker on the top 50.
- Done when: a question returns the 5-10 best chunks.

**Week 3: Answers and citations**
- Build the FastAPI endpoint: question, retrieve, LLM answer with chunk IDs.
- Map each citation to paper and page.
- Add query decomposition.
- Add a verifier that checks each claim against its cited chunk.
- Done when: every answer shows verifiable sources.

**Week 4: Evaluation and demo**
- Write ~30 test questions with known answers.
- Measure recall@k and faithfulness for keyword only, hybrid, and hybrid + reranker.
- Build a simple UI where clicking a citation shows the source passage.
- Write the README with an architecture diagram and a results table.
- Record a 2-minute demo video.

Tip: the results table from Week 4 is the strongest portfolio asset. Do not skip it.

---

## Week 1 code: fetch_arxiv.py

Downloads papers from arXiv and saves their metadata. Uses only the Python standard library, so there is nothing to install.

**Run it**

```
python fetch_arxiv.py --max 20
```

On Mac or Linux, use `python3` if `python` does not work. Start with 20 papers to test, then use 200.

**Output**

```
data/
  pdfs/            the downloaded PDFs
  papers.json      title, authors, abstract, links for each paper
```

**What the script does**
1. `search_arxiv`: asks arXiv for one page of results and turns each paper into a small dictionary.
2. `collect_papers`: keeps asking for the next page until it has enough papers, waiting 3 seconds between requests.
3. `download_pdf`: saves one PDF, and skips it if already downloaded.
4. `main`: creates folders, runs the steps above, and saves `papers.json`. If one download fails, it prints an error and continues.

**Tools used (all built into Python)**
- `urllib.request`, `urllib.parse`: visit websites and build search URLs.
- `xml.etree.ElementTree`: read arXiv's XML reply.
- `json`: save metadata.
- `time`: pause between requests.
- `argparse`: accept options like `--max 20`.
- `pathlib.Path`: handle files and folders.

**Pagination**
- arXiv returns a limited number of results per request, so the code asks in pages.
- `PAGE_SIZE = 100` is the most papers per request. `--max` is the total you want.
- Each request asks for `min(PAGE_SIZE, papers still needed)`.
- Example for 250 papers: request 1 asks for 100, request 2 asks for 100, request 3 asks for 50.

**Rate limit**
- arXiv is a free shared service and asks for about one request every 3 seconds.
- `time.sleep(3)` makes the script wait, so it does not overload arXiv or get blocked.

**Limitations (good to mention in interviews)**
- No retry if a request fails (could add retry with backoff).
- Downloads one at a time (could use threads or async).
- Does not check that a PDF is valid.
- Supports arXiv only.

---

## Interview prep

**Likely questions**
- Walk me through your project's architecture.
- Why hybrid search instead of only vector search?
- Why a reranker? What does it add?
- How do you stop the AI from making things up?
- How did you measure that it works?
- What were the hardest problems, and what would you improve?

**Strongest answer:** "I tested keyword-only, hybrid, and hybrid with reranking, and here is how the numbers changed."

**One-line pitch:** A research assistant that finds the right papers, answers your question from them, and proves every claim with a citation.

