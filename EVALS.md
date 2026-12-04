# Evaluation

The evaluation requests and hand labels are not in this repository. All hand labels were made by the author.

## 1. Retrieval: does the search find the right papers?

All of the agent's search tools rank papers by vector search, so it is tested first on its own, on two public benchmarks with human relevance judgments.

| Benchmark | Metric | BM25 | TF-IDF | Base model (not fine-tuned) | Fine-tuned model (used by the agent) |
|---|---|---|---|---|---|
| RELISH: similar papers, 137 seed papers ranking their judged candidates | nDCG@10 | 0.75 | 0.77 | 0.83 | 0.82 |
| | MRR@10 | 0.82 | 0.83 | 0.86 | 0.88 |
| NFCorpus: 323 short health queries | nDCG@10 | 0.32 | 0.32 | 0.36 | 0.36 |
| | MRR@10 | 0.53 | 0.52 | 0.57 | 0.57 |

nDCG@10 measures the order of the whole top 10. MRR@10 measures how high the first relevant paper is (RELISH: the first fully relevant one). For both, 1.0 is the best possible. On RELISH, each seed paper ranks only its judged candidates; seeds without a relevant one are left out. On NFCorpus, each query ranks the whole corpus and papers without a judgment count as not relevant, as is standard for this benchmark. Scores are comparable within a row, not between benchmarks.

- **Why fine-tune:** the agent's topic filters and exclusions need readable topics, which the base model doesn't have. Search quality stays the same: the two models are within 0.02 on every metric.
- **Keyword baselines:** simple, untuned implementations.
- **Through the agent:** NFCorpus also shows whether the agent ranks worse than vector search on its own. On 30 of its queries, which are short and have no exclusions, it does not: on those 30, nDCG@10 is 0.28 for the agent and 0.29 for vector search, within the noise. Topics come from the same embedding that ranks the papers, so the ranking already reflects them; they are useful for conditions and exclusions, not for better ranking.

## 2. Generation: are the summaries true to the abstract?

The check follows RAGAS faithfulness: each summary is split into single claims, and a judge model decides whether the paper's title and abstract support each one. That gives 546 claims from the 159 summaries written for the 30 test requests in section 3 that returned papers. Three models judged the same claims. None of them wrote the summaries (`gpt-oss-120b` did).

| Judge model | Claims supported |
|---|---|
| `qwen3.8-27b` | 93% |
| `gpt-oss-20b` (same model family as the writer) | 89% |
| Claude Sonnet* | 96% |
| **Majority vote** | **93%** |

\* Run as an agent with similar instructions, outside RAGAS.

- **Result:** 89–96% of summary claims are backed by the abstract, depending on the judge.
- **Agreement:** all three judges agreed on 88% of the claims (471 supported, 12 not) and were split on the other 63.

## 3. Agent: does it pick the right tools?

32 handwritten requests, not used for tuning, run once with the LangGraph agent. For each request, one or more first searches are marked as correct. With only one wanted topic, "all of" and "any of" mean the same, so both count. When no topic fits part of a request, a search that leaves that part out also counts.

| Request type | Correct first choice |
|---|---|
| One or more topics, no exclusion | 12 / 12 |
| Topics with an exclusion ("but not about X") | 7 / 8 |
| Pasted abstract, with or without conditions | 6 / 8 |
| No matching topic: search by meaning | 2 / 2 |
| Medical advice: decline without searching | 2 / 2 |
| **All** | **29 / 32** |

- **Result:** topic requests, with or without an exclusion, almost always get the right search; pasted abstracts are weaker. In 2 of the 3 misses, the agent ran a plain similarity search instead of using the topics or the pasted abstract; in the other, it added a topic the request didn't mention.
- **Cost:** about 2 seconds and 12,000 tokens per request.
- **Scope:** pauses are not part of this run. Tested at commit `a505ce3`.

## 4. Exclusions: are excluded subjects really left out?

Standard similarity search does not explicitly enforce negation: including an excluded subject in the query can make papers about that subject more similar to the query. Three methods are compared:

- **Vector search:** the full request, ranked by similarity.
- **Vector search + keyword filter:** the same results without papers whose title or abstract contains the excluded word.
- **Agent:** excludes by topic, then checks the abstracts.

They ran on three sets of requests, 23 in total. For each method, the first 3 papers were labelled by hand as on the excluded subject or not, without knowing which method returned them.

| Set | Requests | Vector search | + keyword filter | Agent |
|---|---|---|---|---|
| Test requests with an exclusion: 8 with topics, 2 with a pasted abstract | 10 | 8 / 30 | 0 / 29 | 0 / 26 |
| Excluded subject usually written with other words (e.g. "medication" vs. "antidepressants") | 5 | 5 / 15 | 5 / 15 | 1 / 15 |
| Two topics with a close exclusion, or two exclusions | 8 | 15 / 24 | 8 / 24 | 1 / 24 |
| **All** | **23** | **28 / 69 (41%)** | **13 / 68 (19%)** | **2 / 65 (3%)** |

Numbers are first-3 papers on the excluded subject (lower is better). The keyword filter and the agent returned fewer than 3 papers for some requests, so their totals are lower.

- **Result:** in 11 of the 23 requests, no method returned a paper on the excluded subject, so these requests do not distinguish between the methods. In the other 12, the share of papers on the excluded subject was 78% for vector search (28 of 36), 37% for the keyword filter (13 of 35) and 6% for the agent (2 of 36). A keyword filter removes the excluded subject when papers use the excluded word, but not when they use other words ("milk" for dairy, "fibre" for fiber).
- **The agent's 2 misses:** one paper discusses the excluded subject only after the first 1,000 characters, which is all the abstract check reads. The other looks at the excluded subject only in a side analysis, and the check wrongly kept it.
- **How the requests were chosen:** the second and third sets were written for this check and fixed before any run. For the third, the excluded subject had to be common among the papers on the wanted subjects (in 14–38% of them, by a simple word count), so that excluding it really matters.
