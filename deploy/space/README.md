---
title: Same thing, for less
emoji: 🏷️
colorFrom: yellow
colorTo: green
sdk: docker
app_port: 8501
pinned: false
license: odbl
short_description: Find the same supermarket product for less, in Spain
---

# Same thing, for less

PAIBS hackathon, ESADE, Team 3: Anna Ymbern, Pati Cerda, Helena Collart,
Jana Biosca.

Find a product you usually buy and see the closest alternatives sold in
Spain, with Mercadona's price per kilo, the saving, and the Nutri-Score and
Eco-Score of each one.

Products, ingredients and scores: Open Food Facts (ODbL). Prices: Mercadona
via OpenCesta (ODbL) and Open Prices. The match combines a sentence-embedding
model we finetuned on 28 Open Food Facts categories with TF-IDF on pieces of
words.

Code, data pipeline, benchmarks and our log of decisions:
https://github.com/annaymbern/Hackathon-Challenge1
