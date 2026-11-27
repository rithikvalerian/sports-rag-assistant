# Sports Knowledge Assistant (RAG demo)

Q&A over Wikipedia articles on football and tennis: FastAPI + OpenAI embeddings + Chroma, traced and evaluated with LangSmith.

## Setup
pip install -r requirements.txt

### Sample `.env` format
```env
OPENAI_API_KEY=paste-your-openai-key-here
LANGSMITH_API_KEY=paste-your-langsmith-key-here
LANGSMITH_TRACING=true
LANGSMITH_AGENT_ID=rag-study-assistant
LANGSMITH_AGENT_ENVIRONMENT=development
```

## Run
python fetch_sources.py     # downloads sample articles into ./data
python ingest.py            # chunk + embed + store
uvicorn app:app --reload    # try POST /ask at http://127.0.0.1:8000/docs
python eval.py              # scores the test set; see results in LangSmith

## MCP server
'mcp_server.py' exposes the knowledge base as an MCP server with two tools:
  1. 'search_sports_kb(query, k)': returns the top chunks and their sources (the calling model writes the answer).
  2. 'ask_sports_kb(question)': returns a full grounded answer plus sources.

Check it with python test_mcp.py. To use it from Claude Desktop, add the following configuration to claude_desktop_config.json (adjust the paths to your project; use the virtual environment's Python):

json
{
  "mcpServers": {
    "sports-kb": {
      "command": "C:\\Projects\\sports-rag-assistant\\venv\\Scripts\\python.exe",
      "args": [
        "C:\\Projects\\sports-rag-assistant\\mcp_server.py"
      ]
    }
  }
}

Restart Claude Desktop afterwards.

## Design notes
1. Chunks: 200 words with 40-word overlap.
2. Retrieval: top-4 by cosine similarity, then top-8 later on.
3. The prompt restricts answers to the context and allows "I don't know".
4. Eval: keyword match, correct source retrieved, LLM judge. Failures are analysed in the table below.

## Eval findings

**SETUP:**
17-question set in LangSmith ('sports-assistant-eval-v3'): simple facts, list and comparison questions, two questions that should be refused, and six questions about individual players.
Corpus: 150 Wikipedia articles, 3,568 chunks (200 words, 40-word overlap). Embeddings: text-embedding-3-small. Answers and judge: gpt-6-luna.

**METRICS:**
1. 'source_hit': fraction of the expected articles that were retrieved (article-level).
2. 'keyword_match': fraction of expected keywords found in the answer (case, accent and apostrophe-insensitive).
3. 'judge_correct': LLM judge decides whether the answer is correct and grounded, or a correct refusal.

**RESULTS** top-k 4 vs 8 (same questions, same index):

Metrics for k=4:
1. judge_correct = 0.88 (15/17)
2. keyword_match = 0.75
3. source_hit = 0.97

Metrics for k=8:
1. judge_correct = 1.00 (17/17)
2. keyword_match = 0.88
3. source_hit = 0.97

**WHAT HAPPENED AT k=4?**
Two questions failed outright: "Which club did Barcelona sign Neymar from?" and "Which club did Ronaldinho join Barcelona from?". The assistant answered "I don't know", while 'source_hit' was 1.00 for both: the right article was retrieved, but the sentence containing the answer was not among the 4 chunks sent to the model. The refusals were the desired behaviour (no guessing), but they were still failures. Raising k to 8 fixed both (judge 17/17). This is consistent with the answer sentence ranking between 5th and 8th for these queries.

**SCORER ARTIFACTS:**
The remaining 'keyword_match' gap is mostly wording, not wrong answers. "Which country is Serena Williams from?" was answered "the United States" (expected keyword "american"), and for Johan Cruyff the answer was "the Netherlands" (expected "dutch"). A synonym list per question would remove this class of error. An earlier version of the scorer also failed a correct refusal because of a curly apostrophe; normalising quotes and accents fixed it.

**METRIC LIMITATION:**
'source_hit' is article-level, so it scored 1.00 on both failed questions. It cannot detect that the answer chunk was missed. A chunk-level check (does any retrieved chunk contain the expected answer?) would have caught them. 'source_hit' also stayed at 0.97 in both runs: the MSN question retrieved only one of the two articles I expected, while its answer was judged correct, so my expected-sources list for that
question may be too strict.

**LIMITATIONS:**
1. 17 questions is a small set: one question moves a score by about 6 points.
2. One run per setting; model outputs vary between runs.
3. k was chosen after seeing failures on this same set, so the improvement is likely optimistic. A held-out question set would be the proper check.
4. The judge is the same model family as the generator and does not see the source text.
5. Expected answers were written by hand from the articles.
6. k=8 sends about twice as much context per question, so cost and latency rise.

**Next steps.** Hybrid (keyword + vector) search, a reranker, smaller chunks, a chunk-level retrieval metric, synonym lists for keyword scoring, and a larger held-out test set.
