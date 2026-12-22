# DoubtDesk

A multimodal RAG tutor for STEM textbook PDFs, built as a LangGraph pipeline on FastAPI and Postgres with pgvector.

- **Retrieval:** hybrid search (pgvector embeddings plus Postgres full-text with BM25-style weighting), fused with reciprocal rank fusion and reranked by a cross-encoder. Pages for a named figure or table are pinned to the top.
- **Multimodal answers:** OCR for scanned pages, figure and table detection when the PDF is read and page images sent to the model only when the question or the page needs them.
- **Guardrails:** GovTech's off-topic classifier screens each question before any search and a second model (Qwen3 VL on Bedrock) checks every answer, with one rewrite on rejection. Citations must point to pages that were retrieved.
- **Memory:** follow-up questions are rewritten from recent and semantically similar earlier exchanges.
- **Tracing:** every step of every question is traced in Langfuse.
- **Evaluation:** 300 questions scored with RAGAS.

It runs with Docker Compose on AWS EC2. Every local model runs on the CPU in ONNX Runtime.

![DoubtDesk answering a question from a chemistry chapter, with page citations](assets/answer.png)


## What it does

- **Answers from your PDFs.** Ask about any uploaded chapter. The answer is labelled "From documents" and cites PDF pages. Clicking a citation opens that page.
- **Reads figures and tables.** Scanned pages are read with OCR. Questions about a figure, a table or a diagram are answered from an image of the page, not only its text.
- **Follows a conversation.** "Why?" or "give an example" is understood from the earlier questions in the same chat.
- **Answers general questions too.** If the PDFs don't cover a study question, the answer comes from general knowledge, says so and cites nothing.
- **Stays on topic.** Questions that aren't about studying (recipes, cricket, shopping) get a polite refusal.
- **Shows the answer as it's written.** Answers stream word by word, with maths rendered by KaTeX.
- **Keeps your chats.** Up to 30 conversations per account, each with its own history and selected PDFs.
- **Accounts and plans.** Email sign-up with verification and daily question and token limits per plan.

## How it works

```mermaid
flowchart TD
    U["Browser<br/>React + Vite"] --> NG["nginx"]
    NG --> API["FastAPI"]
    PDF["PDF upload"] --> API
    API --> ING["Background ingestion<br/>text · OCR · layout cleanup<br/>figures and tables · page images"]
    ING --> DB[("Postgres + pgvector")]
    ING --> IMG[("Page images<br/>local disk or S3")]

    subgraph TRACE["Langfuse trace: every step, from question to answer"]
        MEM["Memory<br/>last 2 exchanges + up to 3 similar earlier ones"] --> PR["Rewrite the follow-up + 3 paraphrases<br/>Qwen3 235B on Bedrock"]
        PR --> SC{"Scope classifier<br/>GovTech off-topic model, ONNX"}
        SC -->|"all 3 paraphrases off-topic"| R["Polite refusal"]
        SC -->|"no PDF selected"| GK
        SC -->|"study question"| HS["Hybrid search<br/>pgvector + Postgres full text, fused with RRF"]
        HS --> RR["Cross-encoder rerank<br/>pin named figures and tables · add neighbour chunks"]
        RR --> EV{"Which evidence?"}
        EV -->|"text is enough"| GT["Grounded answer<br/>gpt-6-luna on the page text"]
        EV -->|"figure, table or weak text"| GV["Grounded answer<br/>page text + up to 2 page images"]
        EV -->|"evidence too weak"| GK["General-knowledge answer<br/>no PDF citations"]
        GT & GV --> CC{"Citation check:<br/>only pages that were retrieved"}
        CC --> OJ{"Output judge<br/>Qwen3 VL on Bedrock"}
        GK --> OJ
        OJ -->|"rejected: rewrite once with its feedback"| OJ
        OJ -->|"passed"| ANS["Answer with clickable page citations"]
        OJ -->|"rejected twice"| FB["General-knowledge answer, checked again,<br/>or 'I couldn't verify an answer'"]
    end

    API -->|"question"| MEM
    HS & MEM --> DB
    GV --> IMG
```

### Reading a PDF

An upload returns at once and the PDF is processed in the background:

1. **Text, or OCR when there isn't any.** PyMuPDF reads each page. A page with almost no text that is mostly an image or whose text is mostly unreadable characters, is read with Tesseract OCR instead.
2. **Clean-up.** Running headers, footers, page numbers, rotated text and watermarks repeated across pages are removed.
3. **Figures and tables.** Images and vector drawings are measured on every page. Repeated logos and background layers are ignored. Pages with a large figure, a ruled table or a caption such as "Fig. 11.3" or "Table 5.3" are marked as visual pages and their captions are stored.
4. **Page images.** Every page is saved as a 150 dpi image, on local disk or in S3.
5. **Chunks.** Text is split into chunks of about 200 tokens along sentence boundaries, never more than 240, with up to 60 tokens of overlap. Headings stay with the text under them and formula and table lines are kept whole.
6. **Search indexes.** Each chunk gets a MiniLM embedding in pgvector (HNSW index) and two full-text indexes in Postgres: one with English stemming and one without.

A PDF that was uploaded before, by anyone, is recognised by its SHA-256 and not processed again.

### Answering a question

1. **The question is made self-contained.** A follow-up like "why?" is rewritten using the earlier exchanges and three paraphrases are written.
2. **The scope classifier checks it.** A cross-encoder from Singapore's GovTech, trained to spot off-topic prompts, compares each paraphrase with DoubtDesk's purpose. The question is refused only if all three paraphrases are off-topic, so one odd rewording can't block a real question.
3. **Retrieval finds the evidence** (see below).
4. **The evidence is chosen.** If the text is enough, the model answers from the text. If the question names a figure or table, or the best pages are visual pages or have garbled text, up to two page images are sent too. If the evidence is too weak, the answer comes from general knowledge instead.
5. **The answer is written and its citations checked.** The model cites short labels such as (S1), which are mapped back to real pages. Citing a page that wasn't retrieved, or giving a grounded answer with no citations, fails the check.
6. **The output judge reviews it.** A second model, Qwen3 VL on Amazon Bedrock, scores relevance, completeness, safety and, for answers from the PDF, whether every claim is in the cited text. A failed answer is rewritten once with the judge's feedback. If it fails again, a general-knowledge answer is tried and checked in its place. If that also fails, the student is told the answer couldn't be verified. A question that explicitly asks about "the PDF" is never given a general-knowledge answer; it gets "I couldn't find enough evidence in the selected PDF" instead.

The answer streams while it is written. If the judge rejects it, the text on screen is replaced by the checked version.

### Retrieval

| Step | What happens |
| --- | --- |
| Queries | The rewritten question and its three paraphrases are all searched |
| Dense search | MiniLM embeddings (`all-MiniLM-L6-v2`, run in ONNX) against pgvector, top 20 per query |
| Lexical search | Postgres full text with BM25-style IDF weighting, on both the English-stemmed and the plain index, top 20 per query |
| Fusion | Reciprocal rank fusion (k = 60) of every dense and lexical list into one pool of 20 |
| Reranking | A MiniLM cross-encoder (`ms-marco-MiniLM-L-6-v2`, ONNX) scores each chunk against the question |
| De-duplication | Near-identical chunks from the same page (60% word overlap) are dropped |
| Forwarding | The top 6 chunks go to the answer model, plus up to 3 neighbouring chunks for context |

Neighbour chunks help the model read a sentence that was split across chunks, but they are never counted as retrieved evidence.

### Where things live

| Folder | What is in it |
| --- | --- |
| `src/doubtdesk/api` | The FastAPI routes, the streaming answer and the request flow |
| `src/doubtdesk/graph` | The LangGraph graph: paraphrase, scope, retrieve and choose evidence |
| `src/doubtdesk/guardrails` | The scope classifier, the question rewriting and the refusal messages |
| `src/doubtdesk/retrieval` | Hybrid search, full-text search, reranking and page lookups |
| `src/doubtdesk/ingestion` | PDF reading, OCR, layout clean-up, figure and table detection, chunking and embeddings |
| `src/doubtdesk/answering` | Grounded, visual and general answers, citation checks and the output judge |
| `src/doubtdesk/memory` | Conversation history and memory search |
| `src/doubtdesk/observability` | Langfuse tracing |
| `src/doubtdesk/auth`, `quotas.py` | Accounts, sessions, email and plan limits |
| `src/doubtdesk/analytics` | Token and cost tracking per request and the admin endpoints |
| `src/doubtdesk/storage` | Page images on local disk or S3 |
| `frontend/` | The React app |
| `tests/` | Python tests |

## Tools and techniques

| Part | Used | Why |
| --- | --- | --- |
| Backend | Python 3.12, FastAPI, Uvicorn, psycopg 3 with a connection pool | Async API that streams answers as server-sent events |
| Orchestration | LangGraph | The question flow as a graph with clear branches for refusal, retrieval and fallback |
| Database | Postgres 17 with pgvector | Vectors, full-text search, chats and usage in one database |
| Answer model | OpenAI `gpt-6-luna` | Text and image input, structured output and streaming |
| Question rewriting | Qwen3 235B on Amazon Bedrock | Rewrites follow-ups and writes paraphrases at low cost |
| Scope guardrail | GovTech `stsb-roberta-base-off-topic` cross-encoder, run in ONNX Runtime | Off-topic check on the CPU, with no model call |
| Output guardrail | Qwen3 VL 235B on Amazon Bedrock | A judge from a different maker than the answer model |
| Embeddings and reranking | `all-MiniLM-L6-v2` and `ms-marco-MiniLM-L-6-v2`, run in ONNX Runtime | Fast CPU inference without PyTorch |
| PDF reading | PyMuPDF, Tesseract OCR | Text, layout, drawings and page images from one library, OCR for scans |
| Tracing | Langfuse | Every step of every question, with its tokens, cost and timing |
| Accounts | Argon2id passwords, httpOnly session cookies with a CSRF token, email verification and reset over SMTP | Standard, safe sign-in |
| Frontend | React 19, Vite, Tailwind CSS 4, react-markdown, KaTeX | Chat with streamed answers, maths and page previews |
| Deployment | Docker Compose on AWS EC2: the API, nginx serving the frontend, Postgres; S3 optional | One command to run the whole app, locally or on the server |
| Evaluation | RAGAS, with DeepSeek V3.2 on Bedrock as the judge | Scored by a model from a different maker than the answer model |
| CI | GitHub Actions | pytest with an 80% branch-coverage gate, Vitest, a production build and Playwright on every push |

Techniques worth pointing out:

- **Multimodal answers.** Pages are classified as text, scanned or visual when the PDF is read. At question time, a page image is sent only when the question or the page needs it, so most answers stay text-only and cheap.
- **Hybrid retrieval.** Dense and lexical search run in parallel and are fused with reciprocal rank fusion(RRF), then reranked by a cross-encoder. Lexical search catches exact terms (formulas, names, numbers) that embeddings blur.
- **Two guardrails.** The scope classifier runs before any search and the output judge checks every answer after it is written. Retrieved PDF text is treated as data, so instructions hidden in a PDF are ignored.
- **Answers you can check.** Grounded answers may only cite pages that were retrieved and each citation opens the page image.
- **Memory that follows the chat.** The last two exchanges are always used, plus up to three earlier exchanges from the same chat that are close in meaning (pgvector search on past questions and answers, within the same PDFs). Refusals and unverified answers are never remembered. Memory is used only to understand the question, never as evidence for the answer.
- **Tracing.** Each question is one Langfuse trace: rewriting, scope, retrieval, evidence choice, answer, judge and any rewrite, with each model call's tokens and timing. Token use and latency for every model call are also stored in Postgres for the admin view.
- **CPU-friendly.** All local models run in ONNX Runtime with no PyTorch. That cut startup from 50 s to 17 s and idle memory by a third.

## How it is tested

- **Unit and integration tests:** pytest for the backend, with at least 80% branch coverage enforced in CI and Vitest for the frontend.
- **End-to-end tests:** Playwright drives the real frontend against the real API, with the models faked.
- **Evaluations:** 300 questions written from different science textbooks, covering definitions, explanations, numericals, figures, tables, questions spanning two pages, questions not in the PDFs and off-topic questions. Answers are scored with RAGAS, using DeepSeek V3.2 as the judge.

| Metric | Score |
| --- | --- |
| Faithfulness | 0.97 |
| Context recall | 0.96 |
| Context precision | 0.81 |
| Factual correctness | 0.81 |
| Answer relevancy | 0.80 |
| hit@4 | 0.97 |
| hit@1 | 0.83 |
| MRR | 0.90 |
| Grounding rate | 91% |
| Not-in-PDF handled | 1.00 |
| Off-topic refused | 0.95 |
| Median latency (TFT) | 5.8 s |

## Known limits

- **PDFs only,** up to 25 MB and 300 pages each.
- **English OCR.** Scanned pages are read with Tesseract's English model.
- **Tables are the hardest questions.** They score lowest of all question types in the evaluation.
- **Some exercises are answered from general knowledge.** Worked numericals are sometimes answered correctly but without citing the PDF page they came from.

## Run it yourself

You need Docker, an OpenAI API key and an Amazon Bedrock API key. SMTP, Langfuse and S3 are optional.

**1. Settings.** Copy `.env.example` to `.env` and fill in at least these:

| Setting | What it is |
| --- | --- |
| `OPENAI_API_KEY`, `OPENAI_MODEL` | The answer model |
| `AWS_BEARER_TOKEN_BEDROCK`, `AWS_REGION` | Bedrock, for the output judge and question rewriting |
| `PARAPHRASE_PROVIDER` | `bedrock_openai` to rewrite questions on Bedrock, `openai` to use the answer model |
| `SMTP_HOST`, `SMTP_PORT`, `SMTP_USER`, `SMTP_PASSWORD`, `SMTP_FROM` | Sends the sign-up and password-reset emails |
| `AUTH_ALLOWED_ORIGINS` | The address the app is opened from |

To run without Bedrock, set `OUTPUT_JUDGE_ENABLED=false` and `PARAPHRASE_PROVIDER=openai`. Answers are then not checked by the judge.

**2. Start everything,** with the bundled Postgres:

```bash
docker compose --profile localdb up -d --build
```

Open http://localhost. The first start downloads the local models, so it can take a few minutes.

The live app runs the same way, with Docker Compose on an AWS EC2 instance.

To use your own Postgres instead, set `DATABASE_URL` in `.env` and leave out `--profile localdb`. To stop the app:

```bash
docker compose --profile localdb down
```

### Optional extras

- **Tracing.** Set `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY`, plus `LANGFUSE_BASE_URL` if you don't use Langfuse's default cloud region.
- **Page images in S3.** Set `STORAGE_BACKEND=s3` and `S3_BUCKET_NAME`.
- **Admin endpoints.** Set `DOUBTDESK_ADMIN_KEY` to see usage and cost and to change a user's plan.

### Working on the code

You also need [uv](https://docs.astral.sh/uv/) and Node.js 24. Start only the database in Docker:

```bash
uv sync
docker compose --profile localdb up -d postgres
uv run uvicorn doubtdesk.api.main:app --port 8000
```

In a second terminal:

```bash
cd frontend
npm install
npm run dev
```

Open http://localhost:5173.

### Tests

The backend tests need the Postgres container running; they create their own `doubtdesk_test` database.

```bash
uv run pytest tests
cd frontend
npm test
npm run test:e2e
```
