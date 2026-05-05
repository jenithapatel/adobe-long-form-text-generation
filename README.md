# PAG Implementation and Metric Evaluation 

Reproduction of Table 2 from the Adobe PAG paper using Azure OpenAI on the
LongLaMP benchmark. Five methods x three tasks:

| Group | Method |
|---|---|
| Non-Personalized | No Profile |
| Non-Personalized | Randomize profiles |
| Retrieval-Augmented | LongLaMP (contriever) |
| Agentic (Ours) | PAG (1-step; contriever) |
| Agentic (Ours) | PAG (contriever) |

## Setup (one time)

1. Drag the `PAG-Capstone-Azure/` folder into your Google Drive's `MyDrive`.
2. In any of the three notebooks, click the key icon in Colab's left sidebar
   and add four secrets:

   - `AZURE_OPENAI_KEY` — your Azure OpenAI resource key
   - `AZURE_ENDPOINT` — e.g. `https://my-resource.openai.azure.com/`
   - `AZURE_API_VERSION` — e.g. `2024-08-01-preview`
   - `AZURE_DEPLOYMENT` — your deployment name (e.g. `gpt-5.4-nano`),
     **not** the model name

   Toggle "Notebook access" ON for whichever notebook needs the secrets.

## Running

For each task you want to score, in this order:

1. Open `01_setup_and_data.ipynb`. At the top set `TASK` to one of:
   - `'generation_abstract'`
   - `'topic_writing'`
   - `'product_review_writing'`

   Set `N_SAMPLES` (default 300; use the size of the test set for full results).
   Run all cells. Outputs land in `data/` and `retrieved/`.

2. Open `02_run_methods.ipynb`. Set `TASK` to match. Set `SMOKE_TEST = True`
   for a 3-record sanity run; flip to `False` for the real run. Run all cells.
   Predictions land in `predictions/<task>/`.

3. After running notebooks 1 and 2 for whichever tasks you want, open
   `03_evaluate_and_table.ipynb` and run all cells. It scores every task that
   has predictions on disk and emits the combined Table 2 to `results/table2.md`.

## Files in this repo

- `code/azure_openai_client.py` — Azure OpenAI wrapper with rate limiter and
  on-disk cache (resumable across notebook restarts).
- `code/pag_prompts.py` — your PSP-builder prompt + the PSP-applier prompt +
  the PAG-1step prompt + per-task formatters.
- `notebooks/01_setup_and_data.ipynb` — load LongLaMP test split, sample with
  fixed seed, run Contriever top-K (GPU autodetect).
- `notebooks/02_run_methods.ipynb` — run the five methods through Azure
  OpenAI, resumable.
- `notebooks/03_evaluate_and_table.ipynb` — score with ROUGE-1 / ROUGE-L /
  METEOR using the LongLaMP repo's evaluator and render Table 2.

## Outputs (created under `MyDrive/PAG-Capstone-Azure/`)

```
data/<task>_test_n<N>.json                      sampled records
retrieved/<task>_contriever_k<K>.json           pre-computed retrievals
predictions/<task>/<method>.json                per-method predictions
cache/cache_azure.jsonl                         prompt -> completion cache
results/<task>_metrics.json                     per-task scores
results/table2.md                               combined Table 2
```

## Switching subsample size or model

- **N**: change `N_SAMPLES` at the top of notebook 01 (and rerun 01 + 02).
  N=30 is smoke-grade; N=300 is paper-iteration grade; the full test set
  (about 4,560 / 1,822 / 2,453 records for abstract / review / topic) is
  publication grade.
- **Model**: the deployment name is the only thing that ties this code to a
  particular model. Change `AZURE_DEPLOYMENT` in your Colab Secrets.

## Resuming after interruption

Both predictions and the prompt cache live in Drive. Re-running notebook 02
picks up where it left off — completed records are skipped, and any prompt
that was already paid for returns from the cache instantly.
