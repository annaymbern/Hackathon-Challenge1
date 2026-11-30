# Side studies

Work we did on the way that the app does not use. Kept because the log refers
to it and the results are real, but not part of the pipeline in the main
README.

| File | What it found |
|---|---|
| `build_catalog.py` | Our first downloader for the 28 categories, through the Open Food Facts search API. On 30 Nov the API was down, so `src/build_off_export.py` reads the official export instead |
| `catalog_benchmark.py` | A benchmark judged by the supermarkets' own categories (148 at Mercadona, 237 at Dia) instead of Open Food Facts tags. Same ranking of the simple methods as the main benchmark |
| `finetune_catalog.py` | Finetuning on Mercadona's categories. Superseded by `src/finetune_off.py`, which trains on Open Food Facts |
| `cross_chain_prices.py` | The same branded product at Mercadona and Dia: of 141, 72 cost the same, 57 are cheaper at Mercadona, 12 at Dia |

Run them from the project root, for example `python extras/catalog_benchmark.py`.
