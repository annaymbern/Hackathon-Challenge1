# Project Log – Team 3

Patricia Cerdà, Helena Collart, Jana Biosca and Anna Ymbern
This is our logbook. Every time we make an important decision, change direction or find a problem, we write it here: what we believed, what we found, what we decided and why. Newest entries go at the top.


## 2 Dec 2026 (before the demo)
### The app, reviewed as if it were someone else's

- **What we found:** the first screen opened on a product whose six closest matches had no price. The list only added up shelf prices, which any shopping app does. Mercadona's photos were 300 px thumbnails. The Eco-Score estimates from last night were not in the app. And the store cards said Ahorramas was "not matched yet" while the first product's price came from Ahorramás, through Open Prices.
- **Decided:**
  - The app is called **SwapScan**. "The same thing, for less" stays as its line.
  - Products with a price are shown by default. The toggle still shows the model on all 24,391.
  - It opens on Climent decaf ground coffee: its closest match (96%) is Hacendado's, 36% less per kilo. A brand you know against an own brand is the case the app is for.
  - **The Greener tab now uses the Eco-Score estimates** where Open Food Facts has none, only at 60% confidence or more (right 70% of the time on held-out products). They are drawn hollow and marked "est." with the confidence, so they never pass for the official grade. 1,467 products with a price gain one. The estimates file is `data/ecoscore_estimates.csv`, made by `src/ecoscore_model.py`; regenerating it moved the accuracy by 0.1 points, so `results/ecoscore.txt` stays as it was.
  - **The list now shows the saving:** each product next to its closest cheaper match of 80% or more, and what the list would cost with those swaps for the same amounts (your pack's weight at the match's price per kilo). Below 80% it proposes nothing: a saving on a different product is no saving.
  - Mercadona photos are asked for at 600 px in the grid and 1,200 px in the big views.
  - The Ahorramas card now says their full price lists are not matched, and that a few of their prices come through Open Prices.

## 2 Dec 2026 (morning)
### Two tries at the one-word weakness, and why both failed

- **The weakness:** on the OpenCesta pairs our model scores an AUC of 0.59 and TF-IDF 0.77. It blurs the one word that changes the product: olive oil against olive pomace oil ("orujo"), integral rice against white.

- **Try 1, rarity (`src/word_conflict.py`):** words that only one name has, weighed by how rare they are in 37,000 product names (brand words dropped by a rule), learned next to TF-IDF and our model with 5-fold cross-validation repeated 20 times.
  - **Result:** AUC 0.771 (0.70 to 0.84) against TF-IDF 0.769. No gain. The rarity signal alone scores 0.48, worse than a coin toss.
  - **Why:** real matches also differ by rare words, because each chain writes names its own way ("sal yodada **fina**" against "sal yodada"). Rarity cannot tell a word that changes the product from one that only describes it.
  - **Said openly:** our first brand rule let Dia's sub-brands through ("Fidias", "Temptation"), giving 0.758. We fixed the rule once, generally, and stopped: trying variants on 347 pairs would be fitting the test.

- **Try 2, learned word weights (`src/learned_words.py`):** 180,396 look-alike pairs from Open Food Facts, labelled "same" when they share their most specific category and "different" when their categories differ and neither is inside the other. Each word gets its own learned weight. Settings chosen on Open Food Facts only; OpenCesta never seen in training.
  - **Result:** inside Open Food Facts it works (0.808 against TF-IDF 0.621, on products held out of training). On OpenCesta it fails: 0.585 against 0.769.
  - **Why, and this is the finding:** the model learned that "orujo" points to *same*. Open Food Facts labels 19 of its 26 olive pomace oils (77%) as plain "olive oils". The labels do not hold the distinction, so no model trained on them can learn it.

- **What this says about our main model:** we finetuned and benchmarked it on those same Open Food Facts categories. They blur "orujo" and "oliva", so the model learned to blur them, and our 68.2% rewards it. The weakness comes from the labels, not only from the model.
- **Decided:** the app stays as it is (the average of TF-IDF and our model). The next step is better labels, not a bigger model: a few hundred hard pairs checked by people (olive against pomace, integral against white, Greek against plain), then a model that reads both names together (a cross-encoder) trained on them.
  

## 2 Dec 2026
### How much does it actually save?

- **What we believed:** we had many numbers about the model and none about what a shopper gets out of it.
- **What we built:** `src/savings.py` runs the Cheaper tab, with its default filters, on all 3,672 products with a price per kilo or litre. Results in `results/savings.txt`.
- **What we found:** for 66% of them, one of the six closest matches costs less, with a median saving of 27% per kilo. Keeping only matches of 80% or more leaves 22% of products, and the saving is still 25%. The saving does not depend on how loose the match is.
- **What we checked by hand:** 15 random cases. About half were a real substitute; the rest were the same kind of product but not the same thing (goat's milk for cow's milk). The 80% cut-off was chosen after seeing examples, so we report it as a check, not as a result.
- **Decided:** the README opens with the 27%, and says next to it what a match does and does not mean.

## 1 Dec 2026 (evening)
### A second model: estimating the Eco-Score that is missing

- **What we believed:** the Greener tab was limited by the data, because only 992 priced products have an Eco-Score.
- **What we found:** 6,468 products in the app have none (4,450 "unknown" in Open Food Facts, 2,018 from Mercadona's website). The Eco-Score is built mostly from the product's category and labels, which we already have as text, so it can be learned.
- **What we built:** `src/ecoscore_model.py`, a classifier on our product vectors, TF-IDF on pieces of words (name, ingredients, labels) and the aisle. Trained on 13,902 products, measured on 3,476 held out. Results in `results/ecoscore.txt`.

| Method | Exact grade | Within one grade | Macro F1 |
|---|---|---|---|
| Most common grade | 26.2% | 56.6% | 5.9% |
| Most common grade in the aisle | 38.4% | 73.6% | 28.5% |
| Our vectors + aisle | 49.3% | 83.7% | 48.6% |
| TF-IDF + aisle | 56.6% | 88.6% | 56.7% |
| **Our vectors + TF-IDF + aisle** | **57.0%** | **89.5%** | **57.0%** |

- **+18.6 points over the aisle baseline** (95% interval about ±1.7). When the model is at least 60% sure, it is right 70% of the time.
- **Same lesson as the search:** our vectors alone lose to TF-IDF, and adding them gains only 0.4 points, which is within the noise.
- **Still open:** the estimates are not in the app yet. If we add them, they must say "estimated" and show the confidence, because an invented grade is as bad as an invented price. Only confident estimates (1,462 priced products) would be shown.

## 1 Dec 2026
### The scanner, reviewed before it goes to main

- **What we added:** a second way in. Next to search, you can scan a barcode with the camera or type its number (read with zxing-cpp). Also a shopping list that adds up only the shelf prices we have, and a section that counts prices per store from the data.
- **The review:** Anna went through the branch before merging, as we agreed in our workflow. Searching, typing a Mercadona barcode, an unknown barcode and the list all worked.
- **What we found:** one bug. After scanning a product and going back to search, the scanner tab said "Barcode … is not in our catalogue yet", for a product it had just found. In a demo, that looks like the app contradicting itself.
- **Decided:** the warning now appears only when a barcode really is missing. Going back to search says "Showing your search" instead.
- **Checked on the store cards:** Dia, Alimerka and Ahorramas really have no barcodes in our data, so "not matched yet" is true, not a placeholder.
- **Still open:** barcode reading was tested on generated images, where it works until the code fills less than about a fifth of the photo. It still needs a test with a real phone and a real pack before we merge.

## 30 Nov 2026 (night)
### How we get the data, then and now

- **In Work 1 we said:** Open Food Facts for the products, Open Prices for the prices, DuckDB to handle the big files.
- **The 300 yogurts (October):** the search API kept failing, so `build_yogurt_dataset.py` streamed the full Open Food Facts CSV export in chunks, and DuckDB queried the Open Prices export. Every yogurt still says `product_source_mode = stream`.
- **The 28 categories (today):** same source, Open Food Facts' own export, but the Parquet version they publish daily on Hugging Face. 7.7 GB, 4.8 million products.
- **We tried the filter in DuckDB first, as planned:** one SQL query, 5 min 19 s. Reading only the country column with pyarrow and fetching the rest only where there are Spanish products: 20 seconds. So pyarrow does the scan and DuckDB does what it is good at: the join with the prices, now in plain SQL in `sql/catalogue.sql`, and the report.
- Rewriting the join in SQL also fixed something: the pandas version picked the aisle for products Mercadona does not sell from a table that included guesses, so legumes ended up under "Aperitivos". In SQL it learns only from products both sides really share. 4,237 products moved to the right aisle.

### The app, redesigned

- **Three tabs, which are also the demo:** Closest match (the AI, mistakes included), Cheaper (the reason anyone would use it), Greener (the course's angle).
- **Price comes first,** because that is what is actually useful. The Cheaper tab only shows close matches that cost less per kilo, closest first, and the headline is the closest cheaper one, not the biggest saving: a big saving on a different product is no saving.
- **Greener:** the close matches with an Eco-Score at least as good as yours. The Eco-Score is Open Food Facts' own. It is on 71% of the catalogue but only on 992 products that also have a price, because the products we took from Mercadona's website do not have one. We say that instead of hiding it.
- **The look** borrows from what a Spanish shopper already reads: the yellow shelf label for your product's price, round offer stickers for the saving, the official Nutri-Score colours, and the pack photo first, like scanner apps such as Yuka.

### Tidying up

- The side studies the app does not use (the benchmark on the shops' own categories, the Mercadona vs Dia price comparison, the first API downloader) moved to `extras/`, with a note on what each one found.
- The app can now be published on Hugging Face Spaces (`deploy/build_space.py`). It needs no model there, only the data and the precomputed vectors, so it builds in a couple of minutes. Work 2 planned this and we never did it.
- The model goes on Hugging Face as `helenacollart/supermarket-similarity`, with a card that says what it was trained on, its numbers, and where it fails.

## 30 Nov 2026 (evening)
### Back to Open Food Facts, and the model finally earns its place

- **What we believed:** the supermarket catalogues were the way to grow.
- **What we found:** the brief is Open Food Facts, and we had drifted away from it. The supermarket data is good for one thing, prices, and that is how we use it now.
- **Decided:** products come from Open Food Facts, prices from Mercadona, joined on the barcode.

### The data

- Open Food Facts' search API was down all evening ("page temporarily unavailable"). For big downloads they ask people to use their full daily export anyway, so we read that instead: 4.8 million products, of which **321,356 are sold in Spain** and **56,370 fall in our 28 categories**.
- **Only 1,505 of Mercadona's 3,523 food products are in Open Food Facts.** That surprised us. For the other 2,018 we take the product from Mercadona's own listing, and the app says so on each one.
- **Result: 59,338 products, 3,791 with a price.** We started this project with 8.
- Open Prices, the Open Food Facts price database, has only 1,153 prices for Spain. It still adds 268 products from shops we have no other data for (Bonpreu, Lidl, Carrefour, Consum).

### The comparison

1,000 products held out of training. A suggestion is right if Open Food Facts files it as the same kind of product:

| Method | Precision@3 |
|---|---|
| Shared word count (declared baseline) | 43.2% |
| Jaccard | 56.1% |
| TF-IDF on pieces of words | 59.0% |
| Pretrained embeddings | 51.8% |
| Our yogurt model | 51.3% |
| **Finetuned on the 28 categories** | **68.2%** |
| Half TF-IDF, half finetuned | 66.9% |

- **The pretrained model loses to TF-IDF**, and our yogurt model does not help outside yogurts. Finetuning is what makes the difference: +16 points over the pretrained model.
- **Our Work 3 rule** (beat the baseline by 10 points): +25 over shared word count. Against the strongest method with no AI, TF-IDF, it is +9.2, just under 10. The two intervals do not overlap (65.9–70.5 against 56.6–61.1), so the gain is real, but we are not going to round it up.
- **Where it still fails:** on the OpenCesta pairs, where "different" means one word changes the product (integral rice against white, Greek yogurt against plain), the finetuned model scores an AUC of 0.59 and TF-IDF 0.77. The model knows what kind of product something is; it blurs the one word that changes it.
- **Decided:** the app averages the two. It costs 1.3 points on the first test and gains 0.14 AUC on the second. We chose the 50/50 split before looking at the results, so it is not tuned to the test.

### The app

- It now searches the whole catalogue: pick an aisle, type a product, see the closest ones with Mercadona's price per kilo and the saving.
- The vectors for all 24,391 products are saved in the repo (17 MB), so the app runs without downloading any model. The yogurt version is still in `app/yogurts.py`.
- It shows Nutri-Score and Eco-Score when Open Food Facts has them, which is the environmental side of the brief.
- **A failure we will show on purpose:** search Hojiblanca extra virgin olive oil and the top suggestion is plain olive oil, which is a different product. It is the same mistake the OpenCesta pairs measure.

## 30 Nov 2026
### From 300 yogurts to the whole supermarket

- **What we believed:** the yogurt demo proved the idea, and making it bigger meant downloading more categories from Open Food Facts.
- **What we found:** Open Food Facts has the ingredients but almost no prices. The prices, and the full catalogue of each shop, are already collected every day by two open projects, so we use theirs instead of writing more scrapers.
- **Decided:** the catalogue now comes from OpenCesta (ODbL, same licence as Open Food Facts) and EasyCompra. OpenCesta's daily snapshot gives the full shelf of Mercadona, Dia and Ahorramas with yesterday's price and the shop's own categories. EasyCompra adds ingredient lists for Mercadona and Dia, and is our only source for Lidl and Alimerka.

| | Listed | Food |
|---|---|---|
| Dia | 5,569 | 4,438 |
| Mercadona | 4,920 | 3,541 |
| Ahorramas | 4,469 | 3,095 |
| Alimerka | 4,468 | 4,262 |
| Lidl | 220 | 172 |
| **Total** | **19,646** | **15,508** |

- **Why we trust OpenCesta:** it publishes its rules. Public endpoints only, robots.txt respected, it says who it is in every request, and it refuses to dodge bot detection. Reading its snapshot means we send no request to any supermarket ourselves.
- **Decided: Carrefour stays out.** EasyCompra gets Carrefour through a browser built to avoid being detected as a bot. OpenCesta tried Carrefour honestly, was blocked, and stopped. We side with stopping. The Carrefour rows also have no price per kilo, so they would not help the comparison anyway.

### Cleaning we did not expect to need

- **Not everything on a supermarket website is food.** Shampoo, bleach, nappies and cat food are in the same catalogue. Mercadona and Dia put every product in a category, so for them it is a lookup. Ahorramas, Alimerka and Lidl do not, so we trained a small classifier on the 10,489 products the other two shops had already filed. It gets 99.5% right on products it did not see, and lets 1.2% of non-food through. Cat food is also caught by name, because a model reads "paté de salmón para gatos" as food.
- **The shops' price per kilo is sometimes wrong.** We recompute it from the price and the pack size and compare. 14,444 agree. The ones that do not taught us three things:
    - Food sold in a liquid (tins, jars, pickles, mozzarella) is priced per kilo of drained weight. That is the law, not a mistake. 126 products.
    - Ahorramas prices multipacks per litre of one can: a pack of four Red Bulls shows four times the real price per litre. 48 products. We correct those.
    - 36 are just wrong, like a ham shoulder at 980 €/kg. The app will not use those to claim a saving.
- **Mercadona's prices depend on the region**, for 162 of its 4,920 products. We show Madrid's and keep the cheapest and dearest region next to it.

### Three months of prices

OpenCesta keeps every daily snapshot since 28 August. We read all 93 of them (one day is missing) and kept only the days a price changed: 62,208 rows instead of 2.5 million. Over those three months, 845 Mercadona products changed price, 404 went up and 303 went down. The biggest moves are fresh produce in season (melon doubled).

### Same product, two shops

OpenCesta also matches Mercadona products to Dia ones. For the 141 pairs that are exactly the same branded product in the same size, 72 cost the same within 1%, 57 are cheaper at Mercadona and 12 at Dia. For the 335 pairs of own brands (Hacendado against Dia's), most cost exactly the same.

### The benchmarks, and an uncomfortable result

- **Checked the 29 core yogurts by hand**, with Claude doing the reading (the file says so in `checked_by`; Helena is going through them again). 24 have the right tag, 3 are partly right, 1 is wrong (a Lupilu baby fruit purée with no milk in it) and 1 is unclear. Of the 10 untagged ones, 5 could be classified, 3 are flavoured yogurts that none of our five types covers, and 2 are not yogurts at all. So the Open Food Facts tags are right about five times in six, and "flavoured" is a gap in our types.
- **A test on labels we did not make.** OpenCesta published 347 Mercadona–Dia pairs judged as equivalent, substitute or different (by language models, with two human corrections). The "different" ones are hard: olive oil against olive pomace oil. On those, word overlap and Jaccard score an AUC of 0.51 and 0.50. That is a coin toss. Jaccard scored 74.5% on our yogurt benchmark, so **our own benchmark was easier than the real task.**
- **A stronger simple method.** We added TF-IDF on pieces of words (three to five letters), which needs no model and no training. It scores **0.77** on the OpenCesta pairs. Any neural model now has to beat that, not word counting.
- **A benchmark for the whole shelf.** Mercadona files its food in 148 subcategories and Dia in 237, decided by the shops themselves. A suggestion is right if the shop put it in the same subcategory. Precision@3 on 1,000 products:

| | Mercadona | Dia | Mercadona → Dia (same aisle) |
|---|---|---|---|
| Random | 1.3% | 1.0% | 5.6% |
| Word overlap | 56.8% | 60.4% | 46.1% |
| Jaccard | 69.5% | 69.2% | 63.1% |
| TF-IDF on word pieces | 69.0% | 70.4% | 66.1% |

- Word overlap is weak inside one shop because it rewards sharing the brand: every Hacendado product shares "Hacendado".
- **Still to run:** the embedding models on these benchmarks, and a model finetuned on Mercadona's subcategories (`notebooks/03_whole_catalogue.ipynb`). It trains only on Mercadona, so Dia tells us whether it learned something general or just Mercadona's filing. The rule from Work 3 stays: it has to beat the best simple method by 10 points, and we write it down if it does not.

## 26 Nov 2026 (evening)
### Prices, and a demo that does not look like a homework exercise

- **The Mercadona scraper works.** 83 yogurts with a barcode: 52 Hacendado, 6 Danone, the rest other brands. That is the only way we get enough prices, because Open Prices only covers 8 of our 300 products.
- **Decided: we never overwrite an Open Prices figure with ours.** Open Prices is a public record of a price somebody saw in a named shop on a named day. Our scrape is one region on one afternoon. We fill the gaps only, and the app says which price came from where.
- **Decided: the app never invents a weight.** When the quantity field cannot be read, it says "size unknown" instead of guessing, because an invented size turns into an invented saving, and a saving nobody can trust is worse than no saving at all.

### The redesign

The page was readable and ugly. It now follows the one layout every shopper in Spain already knows how to read: the shelf label. Product, then price, then underneath in small print the price per kilo, which is the figure that actually lets you compare a 125 g pot against a four-pack.

- The similarity figure is the only loud thing on the page, with a measured bar under it. Everything else is deliberately quiet.
- Green appears only on a saving. The shelf-tag yellow appears once, on the edge of the product you picked.
- Prices are written the Spanish way, 1,79 € and 14,32 €/kg, because every price here comes from a Spanish shop.

- **Still open:** we do not yet know how many of the 83 scraped barcodes match our 300 products. If the overlap is small, the prices are still thin and we say so in the demo rather than pretending otherwise.

## 26 Nov 2026
### We ran the training a second time and the per-type numbers moved

- **What we believed:** the numbers from the 25th were the numbers.
- **What we found:** training is random, so the second run produced a different model. The overall result held, the breakdown did not.

| | Run 1 | Run 2 |
|---|---|---|
| precision@3 | 87.4% | 88.6% |
| Query in another language | 84.6% | 86.2% |
| Drinkable yogurts | 64.3% | **41.2%** |
| Fruit yogurts | 77.6% | 86.4% |
| Plain yogurts | 92.5% | 96.2% |

- **Why it moves:** each type has between one and seventeen test queries. Two suggestions landing differently swing a percentage by twenty points. The simple methods do not move at all, because they involve no randomness.
- **Decided:** we fixed the random seed, so rerunning the training reproduces the same model and anyone can check a number in this log.
- **Also decided:** we quote the overall figure and the language split as results, and the per-type figures as a direction only. A seed makes a number repeatable; it does not make a sample of seventeen big enough.
- **What this does not change:** both runs beat Jaccard by 13 to 14 points and both clear the rule we set in Work 3. The conclusion was never resting on the breakdown.

### Shipped

- The README now assumes the reader knows nothing about the project: clone, install, run, three commands. We wrote it for the swap test, where another team has to get our repo running without asking us anything.
- The finetuned model is published at `helenacollart/yogurt-similarity`, so the app downloads it instead of needing a training run first.

- The demo, `app/app.py`. Pick a yogurt, get the closest ones with their price per kilo and how much you save. There is a switch that puts the pretrained model next to ours on the same product, so anyone can check our claim live instead of taking the table on trust.
- `src/pricing.py` reads the quantity field, which contributors write however they like, and converts prices to euros per kilo. It manages 248 of the 257 products that have a quantity. Where it cannot read the size, the app says so rather than guessing: an invented weight becomes an invented saving.
- The finetuned model is published on the Hugging Face Hub, because it weighs 450 MB and Colab deletes it when the session ends. The code uses a local copy if there is one and downloads it otherwise, so the demo runs anywhere without retraining.

## 25 Nov 2026
### The model works, and it works for the reason we expected

- **What we believed:** embeddings would beat counting words, mostly because half our yogurts have their ingredients written in a language other than Spanish.
- **What we found:** both parts were right, and the second one by a wide margin.
- **Decided:** we keep the finetuned model. It is the one the demo will use.

### The comparison

All five methods over the same 66 held-out products, which none of them was trained on. Percentage of the three suggestions that are the same type as the yogurt searched:

| Method | Overall | Query in Spanish | Query in another language |
|---|---|---|---|
| Random | 42.4% | 46.3% | 21.7% |
| Shared word count (declared baseline) | 65.4% | 67.1% | 54.5% |
| Jaccard | 74.5% | 77.4% | 58.3% |
| Pretrained embeddings | 81.9% | 84.1% | 68.2% |
| **Finetuned embeddings** | **87.4%** | **87.9%** | **84.6%** |

- **Our rule from Work 3 was to keep the embeddings only if they beat the baseline by 10 points.** They beat it by 22. They also beat Jaccard, the stronger simple method, by 12.9.
- **The language column is the real result.** The simple methods lose about 19 points when the ingredients are not in Spanish. The finetuned model loses 3. It nearly removes the problem that made us choose embeddings in the first place.
- Finetuning added 5.5 points over the pretrained model, so training on our own products was worth doing.
- In 95.5% of searches at least one of the three suggestions was a reasonable alternative.

### Where it is still weak

- Drinkable yogurts: 64.3%, the worst of the five types, though still better than Jaccard's 50%. If we have to narrow the demo, that is the type to warn about.
- `low_fat` shows 100%, but there are only one to three such products in the test split. That number means nothing and we are not claiming it.
- 66 test products is a small sample. The gap between the finetuned model and the simple methods is large enough to be convincing; the differences between the top two are not.

### The caveat we are not hiding

The model is trained on the Open Food Facts subcategory tags and then measured on those same tags. The products are held out, so it has not memorised the answers, but the task it is scored on is the task it was trained for. What this proves is that it learned the structure of the categories, which is a bit easier than proving it finds alternatives a shopper would actually accept.

Checking by hand the 29 products marked `core` in `eval_set.csv` is what would close that gap, and it is still pending.

### Fixed along the way

- The DuckDB file would not open in Colab: a database can only be read by the same storage version or newer. The products are now also stored as Parquet, which opens anywhere, and that is what the code reads.
- The notebook's first cell did nothing when re-run, because `git clone` refuses to write into an existing directory, so fixes we pushed never reached it.

## 23 Nov 2026
### We finally measured it: the baseline is better than we thought

- **What we believed:** counting shared words was a weak method and the model would clearly beat it. We also believed our 30 hand-labelled yogurts would be enough to measure with.
- **What we found:** two surprises.
  - The baseline we declared in Work 3, counting shared words, is the weaker of the two simple methods. Dividing by the total number of words (Jaccard) scores 73.7% against 68.3%. Counting raw words sends short ingredient lists to products with long ones, so it collapses on plain yogurts: 43.9% against 82.6%.
  - We do not need to label 30 yogurts by hand. Open Food Facts already tags subcategories (plain, Greek, fruit, drinkable, low fat) for 223 of our 300 products. Those tags are written by different contributors than the ingredient text, so they are independent of what our methods read.
- **Decided:** we use the subcategory tags as our ground truth, we report both simple methods, and the model has to beat Jaccard, not only the baseline we declared.
- **Why:** if we only compare against the method we chose in advance, we are beating the weaker rival and the result means less.

### First numbers

Over the 300 Spanish yogurts, percentage of the three suggestions that are the same type as the yogurt searched:

| Method | All products | Held-out products |
|---|---|---|
| Random | 35.8% | 42.4% |
| Shared word count (our declared baseline) | 68.3% | 65.4% |
| Jaccard | 73.7% | 74.5% |

- Both simple methods lose about 12 points when the yogurt's ingredients are not written in Spanish. Half our dataset is in Italian, English, German or Croatian, so this is where the model has to earn its place.
- 77 of 300 products have no subcategory tag. We report those separately instead of counting them as mistakes, because that is a gap in the dataset, not a failure of the method.

### What we built

- `src/evaluation.py` decides what counts as a correct suggestion and writes `data/eval_set.csv`.
- `src/baselines.py` has the two simple methods and a random one, so we know the floor.
- `src/benchmark.py` runs every method over the same products and prints the table.
- `src/similarity.py` is the embedding model: it turns name plus ingredients into numbers and finds the nearest products.
- `src/finetune.py` adjusts the model on our own products, using the subcategory tags to build training examples.

### Two decisions inside the training

- **We hold out 66 products before training.** The model never sees them, and they are the ones we measure with. Measuring on products it was trained on would give a good mark for memorising the answers.
- **We choose the negative examples ourselves.** The usual shortcut is to treat any other product in the batch as "different", but with only five types that is often another plain yogurt. We would be teaching the model that two plain yogurts are unrelated. Instead, the "different" product always shares no type at all.

- **Still open:** the model has not been run yet, so we do not know whether it beats Jaccard. Also pending: checking by hand the 29 products marked `core` in `eval_set.csv`, to see how often the Open Food Facts tags are wrong.

## 10 Nov 2026
### Change of approach: from own-brand dupes to similar products with prices
- **What we believed:** the most useful tool was a private-label dupe finder: pick a branded yogurt and get its own-brand equivalent.
- **What we found:** limiting the results to own-brand products is a very big restriction. The dataset has no column that marks a product as private label, so we depend on our own hand-made brand list. Only 86 of our 300 yogurts are own-brand candidates, and none of them are verified. It also hides cheaper or better options that happen to be branded.
- **Decided:** the user enters a yogurt (barcode) and the system shows the most similar yogurts by ingredients, of any brand, with their prices next to them. The user decides which one to buy.
- **Why:** it is more useful for someone on a budget, it uses all our data instead of a third of it, and it no longer depends on labels we cannot verify.
- **What stays the same:** the AI part. We still use embeddings of the ingredient lists to decide which products are similar.
- **What changes:** own-brand becomes an optional tag next to each result, not a filter. Prices become critical.
**Our line:** we are building a tool that finds yogurts with similar ingredients and shows their prices, for shoppers on a budget, so they can choose a cheaper alternative to the product they usually buy.

- ### Work 1
- Riskiest question: 

“Can our AI find the yogurts that are really most similar to a given one from its ingredients, and do it better than simply counting shared words?”

- Real/Faked:

Ingestion of Open Food Facts subset (Spanish yogurts): Real. Our script loads 300 products into DuckDB. It is the first 300 eligible, not a representative sample.
Cleaning and filtering: Real. Filters by country, yogurt category, valid barcode and usable ingredient text.
Price join with Open Prices (by barcode): Real. The join works, but only 8 of 300 products have a Spanish price.
Mercadona price scraper: Real, not connected. The script exists, but its output is not joined to the dataset yet.
Own-brand tag: Faked (by hand). A hand-made list of 11 supermarket brands gives 86 candidates, not verified. It is now only an optional tag.
Ingredient text cleaning: Stub. Not built yet. We use the raw text for now.
Embedding model (our AI): Stub. Not built yet. It will return a fixed answer in Work 2 and become real in Work 4. 
Similarity search (top 3 similar yogurts): Stub. Not built yet. It depends on the embeddings.
Environmental impact (Green-Score): Stub. Not built yet. The pipeline does not retrieve this column.
Evaluation set (30 yogurts labelled by type): Stub. Not built yet. Needed to answer the riskiest question.
Baseline (word-overlap rule): Stub. Not built yet. Needed to answer the riskiest question.
Output (Streamlit page): Stub. Not built yet.

- ### Work 2: Our stack

| Component | Tool | Level | Used before? | Alternative |
|---|---|---|---|---|
| Data: yogurts from Open Food Facts | Python script + DuckDB | 1 | 1 member (Jana), DuckDB first used on 28 Oct | Hugging Face `datasets` in streaming mode |
| Data: prices | DuckDB on the Open Prices Parquet file + `requests` scraper for Mercadona | 1 | 1 member (Jana) | A small price CSV filled in by hand |
| Processing: cleaning and joining | pandas | 1–2 | Yes, all 4 | DuckDB SQL |
| AI: embeddings of name + ingredients | `sentence-transformers`, multilingual pretrained model | 3 | Yes, all 4 (embeddings studied in Deep Learning class) | TF-IDF with scikit-learn |
| Similarity search: top 3 | scikit-learn cosine similarity | 2–3 | Yes, all 4 | FAISS or ChromaDB |
| Baseline | Word-overlap rule in plain Python | 3 | Yes, all 4 | TF-IDF similarity |
| Evaluation | CSV with 30 yogurts labelled by type + a script that prints % correct | 3 | Yes, all 4 have built evaluation code | Google Sheet checked by hand |
| Output | Streamlit page: barcode in, 3 similar yogurts with prices out | 2 | Yes, all 4 (Data Visualization class) | Gradio |
| Sharing the demo | Hugging Face Spaces | 4 | No one | Streamlit Community Cloud |
| Team | GitHub repo + GitHub Projects | 0–4 | Yes, all 4 | Trello |

- **Tools nobody has used:** Hugging Face Spaces. We can ask for coaching when we reach Level 4.
- **Why no vector database:** with 300 products, comparing all against all with scikit-learn is instant.
- **Why a pretrained multilingual model:** ingredient lists come in several languages and we have no data to train our own.

### Work 3 – Our benchmark plan

- **Metric:** % of suggested yogurts that are the same type as the yogurt the user picked. For each test yogurt the system suggests 3, so with 30 test yogurts we check 90 suggestions. It matters to the user because it answers: "of the 3 alternatives I get, how many are real alternatives?"
- **Evaluation set:** 30 yogurts from our dataset, 5 of each type: natural, Greek, fruit-flavoured, low-fat / 0%, drinkable and high protein. We include some with ingredients not written in Spanish. We choose them before running any model, save them in `data/eval_set.csv` and do not change them afterwards.
- **How we know the right answer:** we label the type of each yogurt by hand, reading its name and ingredients. A suggestion is correct when its type is the same as the test yogurt's. Two of us check each suggestion without knowing which method produced it.
- **Baseline:** a word overlap rule. It counts the words that two products share in their name and ingredients and suggests the 3 with the most shared words. No AI.
- **Fair comparison:** the baseline and the embedding model get the same text and the same 30 yogurts.
- **Decision rule, fixed in advance:** we keep the embeddings if they beat the baseline by at least 10 points. If not, we log it as a result and decide whether to keep the simple rule or move the AI to another component.

### Work 4 – From stub to real

**Key component:** the similarity model that finds the 3 most similar yogurts. It was a stub at the start of the session. Now it is real and runs inside the skeleton, but it is not measured on the full benchmark yet.

| Component | Today | How it becomes real | How we test it |
|---|---|---|---|
| Similarity model | Real, checked by hand on 3 yogurts | Pretrained multilingual embedding model (`paraphrase-multilingual-MiniLM-L12-v2`) on name + ingredients, then the 3 closest by cosine similarity | Benchmark from Work 3: beat the word-overlap baseline by at least 10 points on our 30 test yogurts |

**What we checked by hand:** we ran the baseline and the model on 3 yogurts.

| Test yogurt | Word-overlap baseline | AI (embeddings) |
|---|---|---|
| Greek-style yogurt, ingredients in English | 0 of 3 Greek: a natural, a Skyr and a 0% yogurt | 3 of 3 Greek, written in German, Spanish and Catalan |
| Greek yogurt, in Spanish | 3 of 3 Greek | 2 of 3 Greek, the third is a natural yogurt |
| Low-fat natural yogurt, in Catalan | 2 natural yogurts and 1 protein product | 3 natural yogurts, but we cannot tell from the name whether they are low-fat |

- **What we learned:** the model helps most when the ingredients are in different languages, which happens in about half of our dataset. When both products are in Spanish, counting words works just as well. Neither method seems to capture "low-fat" well.
- **What could still fail:** three cases are not a result. The model may not beat the baseline by 10 points on the 30 test yogurts. Almost none of the suggested yogurts has a price.
- **What blocked us:** the DuckDB file could not be opened with a different DuckDB version, so we exported the data to CSV and the code now reads the CSV.
- **Level:** we started the session at Level 1 and we are now at Level 2 (the skeleton runs end to end). Level 3 needs the benchmark result.
- **Next steps:** check the 30 test yogurts by hand, decide whether low-fat counts as its own type, run the benchmark for both methods and log the result. Then connect the Mercadona prices.
  
## 28 Oct 2026
- **Tasks:** merging and cleaning the data.
- **Realizations:** we realized that we wanted our solution to be more environmentally oriented, so we are considering joining an additional CSV with Green Scores.
- **Data retrieval:** developed a Python pipeline to retrieve Spanish yogurt products from Open Food Facts and match them with Open Prices using barcodes.
- **Technical challenges:** the Open Food Facts API returned errors, so we switched to processing the dataset in chunks. We also introduced DuckDB to handle large price datasets more efficiently.
- **Initial results:** retrieved 300 yogurt products, including 86 potential private-label products, but only 8 had available Spanish prices.
- **Decision:** keep products without prices for ingredient-based similarity and explore additional price sources if needed. Next, we will expand the dataset and validate the DuckDB integration.

## 25 Oct 2026
- **Found:** the dataset has no prices and doesn't say which products are own-brand.
- **Decided:** we'll join it with Open Prices using the barcode, and mark own brands by hand.


## 30 Sep 2026
- **Decided:** out of 5 ideas, we chose Idea 3 (dupe finder) and Idea 4 (best quality per €), because they work with the data and the AI does the hard part.


