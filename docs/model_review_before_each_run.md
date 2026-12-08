# Model review before each client run

Standing rule from December 8, 2026 (Nathan, Cape deck page 25: "each audit is a discrete with the latest prompts relevant to the company on the latest models available"). Before every paid collection, Product Development reviews the model each platform is called with, upgrades to the current served model where the API offers one, and records the model ids in the deliverable's method appendix. The ids the API reports back (`model_id` on each row) are the record; the static maps are fallbacks.

## Where the ids are set

| Platform | Setting | Default on December 8, 2026 |
|---|---|---|
| ChatGPT | `OPENAI_SEARCH_MODEL` (app.py, `_call_llm` OpenAI path) | `gpt-5-search-api` (served as `gpt-5-search-api-2025-10-14`) |
| Claude | `CLAUDE_SONNET_MODEL` (app.py `CLAUDE_SONNET`) | `claude-sonnet-4-6` |
| Gemini | app.py Gemini call path; `one_prompt_runner.py` names `gemini-2.5-flash` | Cape December 2 rows report `gemini-3.5-flash-lite` |
| Perplexity | hard-coded in app.py | `sonar-pro` |
| Grok | `XAI_MODEL` (xAI direct) or `XAI_OPENROUTER_MODEL` | `grok-4.7` / `x-ai/grok-4.3:online` |
| Meta AI | `META_MODEL` (collect_surfaces.py, one_prompt_runner.py) | `muse-spark-1.3` |

The pricing table in app.py (`_usage_cost`) must carry a row for any new id, or the ledger under-records spend.

## Checklist

1. List each platform's current served models from the provider's model endpoint or docs. Do not take ids from memory.
2. Set the env var (or edit the hard-coded id) in the run environment. Changing a default in app.py changes the live product for every audit; that is Nathan's decision, made with the verified id in front of him.
3. Add the pricing row.
4. Run one prompt on each platform and confirm `model_id` on the row matches the intended id and that grounding evidence is present.
5. Record the ids in the client's method appendix and in the run summary.

The Cape December 2 run (sonnet-4-6, gemini-3.5-flash-lite) would not have met this bar on Claude or Gemini. The first run under the rule is the Cape monthly audit.
