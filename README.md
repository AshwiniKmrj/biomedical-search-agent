# Biomedical Literature Search Agent

An AI-powered biomedical literature search system combining **custom fine-tuned embeddings, interpretable topic representations, and LLM agents** to make scientific literature search more precise and explainable.

Unlike conventional semantic search, it combines topic-level filtering with a second-stage LLM verification step to reduce papers on excluded subjects. In a hand-labelled evaluation of 23 requests, including deliberately hard ones, papers about excluded subjects dropped from 41% with plain vector search to 3%.

Search using a research question, a pasted abstract, or topics to include and exclude. The agent retrieves relevant papers and generates concise, one-sentence summaries of each. Built with LangGraph over approximately 10,000 biomedical papers.

![Demo: a search for papers on hypertension, but not about diet](docs/demo.gif)

*A research tool, not medical advice.*

## What it does

- **Topic-based filtering.** Search using meaningful biomedical topics. The agent can require, combine, or exclude topics, and each result displays its associated topics.
- **Two-stage exclusion checking.** Exclusions such as "not about diet" are first applied as topic filters. A separate LLM call then checks the beginning of each candidate abstract and removes papers that discuss the excluded subject. If that check fails, the papers are shown and marked as not checked, never hidden silently.
- **One-sentence paper summaries.** Each result gets a short plain-language summary of what the paper studies and how it relates to the request, based only on its abstract.
- **Human-in-the-loop refinement.** If no papers match the requested combination of conditions, the LangGraph agent pauses and suggests changes, showing how many papers match each alternative.
- **Transparent search process.** The interface displays live progress, and "Why these papers?" explains the searches performed and the topics responsible for matching your query with the papers.

## Evaluation highlights

Each part of the system was evaluated separately: exclusion enforcement, retrieval quality, summary faithfulness and agent tool selection.

| Evaluation | Result |
|---|---|
| **Exclusion enforcement** | Reduced papers on excluded subjects from 41% (vector search) and 19% (keyword filtering) to 3% (agent) |
| **Retrieval** | Outperformed BM25 and TF-IDF on RELISH and NFCorpus; fine-tuning preserved base-model retrieval quality |
| **Summary faithfulness** | 89–96% of summary claims supported by the paper abstract (RAGAS-style faithfulness, three different judge models) |
| **Agent tool selection** | Correct first action (the right search, or declining medical advice) in 29 of 32 handwritten test requests |

Exclusion results come from hand labels of the first 3 results for 23 requests. Retrieval was tested on two public benchmarks with human relevance judgments. The agent's test requests were not used for tuning.

See [EVALS.md](EVALS.md) for setups, detailed results, comparisons and failure analysis.

## How it works

![Architecture: indexing and search, with the LangGraph agent, the embedding model, Postgres and the LLM](docs/architecture.png)

<details>
<summary>The agent graph, drawn by LangGraph from the code</summary>

<img src="docs/agent_graph.png" alt="Agent graph, drawn by LangGraph from the code" width="360">
</details>

| Step | What it does |
|---|---|
| `detect` | Embeds the request; for a pasted abstract, also lists its strongest topics |
| `agent` | The LLM selects the next tool or generates the final response |
| `tools` | Looks up topics or searches the papers in Postgres with pgvector |
| `ask_user` | Pauses for the user: offers changes with their paper counts when no paper matches all conditions, or asks whether to search for studies after declining a medical-advice request |
| `verify_and_describe` | Checks candidate abstracts against exclusions and generates one-sentence summaries |
| `finish` | Assembles the final response |

**Stack:** Python, LangGraph, PostgreSQL/pgvector, Gradio, Docker, pytest (210 tests), and optional LangSmith tracing. The system supports OpenAI-compatible APIs and was developed and tested with gpt-oss-120b via Groq.

**Two agent implementations:** the app uses the LangGraph agent (rag/agent_graph.py). A simpler framework-free tool-calling loop (rag/agent.py) uses the same tools, without the pauses and the exclusion check.

<details>
<summary>The agent's 10 tools</summary>

| Tool | What it finds |
|---|---|
| `find_topics` | Finds relevant topic names |
| `search_all_topics` | Finds papers matching all specified topics (max 3) |
| `search_any_topic` | Finds papers matching at least one specified topic |
| `search_by_abstract` | Finds papers similar to a pasted abstract |
| `search_by_abstract_with_topics` | Combines abstract similarity with topic filtering |
| `search_by_description` | Finds papers by semantic similarity, when no topic fits |
| `..._excluding` | Versions of the four searches above, except `search_by_description`, that also exclude papers about specified topics |

All searches rank papers by similarity; searches with topics also move up papers that carry those topics strongly.
</details>

## Demos

**Topic filtering.** The user asks: *"Papers on hypertension, but not about diet."* The agent translates the request into search constraints, finding papers about *Hypertension* while excluding *Diet*. An LLM then verifies the abstracts of the top results, catching an additional diet-related paper that the topic filter missed.

https://github.com/user-attachments/assets/24816ecb-c863-4a52-bb80-c097bfdd5d50

**Human-in-the-loop.** The user asks: *"Papers on both microplastic pollution and diabetes complications."* When no paper matches both topics, the agent pauses, explains why, and offers ways to broaden the search. It shows how many papers each relaxed constraint would retrieve and also offers a semantic search. The user chooses semantic search, and the agent finds related research connecting diabetes with other pollutants, such as PCBs and pesticides.

https://github.com/user-attachments/assets/6156f9ca-c526-4695-9deb-57ca6185c666

## Reliability measures

- **Separate tools for each decision.** AND, OR, exclusion and abstract searches are separate tools with their own schemas.
- **Exclusions can't be dropped silently.** Exclusion tools require an explicit `excluding` argument.
- **No invented topic names.** Topic names must come from a topic lookup; an unknown name returns an error with the closest valid names.
- **Errors go back to the agent.** Invalid tool calls are checked against the schema and returned as errors for the agent to fix. The same error twice in a row stops the run.
- **Bounded execution.** At most 8 agent model calls and 3 searches per request (topic lookups not counted), and tool output is capped in length.
- **Medical advice is declined.** Requests for personal medical advice get no search; the agent offers to search for studies instead.

## Embedding model

The retrieval system uses a custom sentence embedding model based on an Alibaba embedding model, fine-tuned for English biomedical text, built as part of research that is not published yet.

### Model details

| | |
|---|---|
| **Model type** | Sentence Transformer |
| **Base model** | Embedding model from Alibaba, fine-tuned |
| **Domain and language** | Biomedical text, English |
| **Maximum input in this app** | 1,024 tokens |
| **Similarity function** | Cosine similarity |
| **Interpretable topics** | Approximately 300 |
| **Weights and training method** | Not public yet |

### Key properties
- **Interpretable:** some of its dimensions correspond to readable topics, such as "Sleep Physiology and Connectivity".
- **Unified representation:** The same embedding is used for semantic ranking, topic-based filtering, and identifying shared topics between a query and a paper.
- **No separate topic classifier:** Topic information comes directly from the embedding model.

## Limitations & Scope

- **Topics are broad.** Narrow concepts, such as individual genes or rare conditions, may not have dedicated topics and therefore cannot be explicitly required or excluded. However, semantic search can still retrieve papers about them.
- **Topic influence.** Topics are one factor in retrieval, not the only one. Other semantic similarities also contribute to ranking.
- **Summary limitations.** Summaries describe what a study investigates, not necessarily its full findings. They may omit important qualifications, so consult the original abstract before relying on them.
- **Agent explanations.** The agent may incorrectly describe why it changed a search or modified its constraints.
- **Exclusion check.** Papers that only mention excluded subjects but do not explore them are kept on purpose.
- **Dataset coverage.** The collection contains approximately 10,000 papers and does not cover the full PubMed database.

## Next steps

- **Multi-turn refinement.** Let users provide feedback on retrieved papers, such as "more like this" or "less like this", and iteratively refine the existing search while preserving its context and constraints.
- **Larger paper collection.** Expand beyond the current collection of approximately 10,000 papers to cover a broader range of biomedical literature.

## Running it

The embedding model is not public, so the app can't be run from this repo alone. With the model and Python 3.12:

```bash
pip install -r requirements.txt
cp .env.example .env               # fill in the settings
docker compose up -d               # Postgres with pgvector
python scripts/build_dataset.py
python -m scripts.index
python -m app.main                 # http://localhost:7860
```

## Data

RELISH (Zenodo record 14801641, CC BY 4.0) and NFCorpus (BEIR, CC BY-SA 4.0). The papers are not in this repo.
