# gliner-moe runner

Serves `mayank6255/gliner-moe-multilingual`, a zero-shot NER model whose card
lists 40+ languages including Sinhala. It has its own island because the
checkpoint only loads in its author's `gliner` fork on transformers 4.45.

```sh
cd runners/gliner-moe
uv sync --frozen
uv run pytest
uv run uvicorn gliner_moe_runner.server:app --port 8031
```

The first request downloads about 4 GB of weights plus Nomic's 1.9 GB encoder,
which the fork loads before replacing its weights. Set `GLINER_MOE_DEVICE=cuda`
for a GPU. The threshold is 0.2, as in the model card.
