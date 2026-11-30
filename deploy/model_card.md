---
language:
- es
- multilingual
license: apache-2.0
library_name: sentence-transformers
base_model: sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
pipeline_tag: sentence-similarity
tags:
- sentence-transformers
- food
- open-food-facts
datasets:
- openfoodfacts/product-database
---

# Supermarket similarity, 28 categories

A sentence-embedding model that puts supermarket products of the same kind
close together, from their name and ingredient list. Made for the PAIBS
hackathon at ESADE by Team 3 (Anna Ymbern, Pati Cerda, Helena Collart, Jana
Biosca). Code, data and our log of decisions:
https://github.com/annaymbern/Hackathon-Challenge1

## Training

- Base: `paraphrase-multilingual-MiniLM-L12-v2`.
- Data: 11,993 Spanish products from Open Food Facts (ODbL) in 28 supermarket
  categories, the training side of a split by product name.
- Signal: Open Food Facts category tags. Each example is a product, another
  of the same kind, and one of the same category but a different kind (goat
  cheese against cow's cheese), with MultipleNegativesRankingLoss.
- One epoch, 11,873 examples, batch 32, learning rate 2e-5, texts cut at 64
  word pieces, word-embedding table frozen, seed 20261123
  (`src/finetune_off.py --positives 1 --plain-loop`).
- Weights stored in half precision to halve the download. Against the full
  precision model we trained, the vectors agree to a cosine of 0.999999 and
  the top 3 suggestions are identical on the 300 products we checked.

## Results

On 1,000 held-out products, share of the top 3 suggestions of the same kind:

| Method | Precision@3 |
|---|---|
| TF-IDF on pieces of words (no model) | 59.0% |
| Base model | 51.8% |
| **This model** | **68.2%** |

On 347 Mercadona-Dia pairs judged by OpenCesta, where the hard cases differ
by one word (olive oil against olive pomace oil), it scores ROC AUC 0.59
against 0.77 for TF-IDF. It knows what kind of product something is better
than it notices the one word that changes it, so our app averages it with
TF-IDF.

## Use

```python
from sentence_transformers import SentenceTransformer
model = SentenceTransformer('helenacollart/supermarket-similarity')
vectors = model.encode(['yogur griego natural leche nata fermentos',
                        'greek style yoghurt milk cream cultures'])
```
