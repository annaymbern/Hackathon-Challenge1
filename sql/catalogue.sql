-- The table the app reads: Open Food Facts products with a price.
--
-- Run by src/join_prices.py with DuckDB, which queries the Parquet files in
-- data/ directly, as if they were tables, without loading them into Python.
-- Inputs, registered as views before this runs:
--   off            data/off_spain.parquet       (Open Food Facts, Spain)
--   shop           data/supermarkets.parquet    (Mercadona and four more chains)
--   history        data/price_summary.parquet   (three months of prices)
--   open_prices    the Open Prices export        (receipts and shelf photos)
-- Python functions registered as SQL functions:
--   grams(quantity)      pack size in grams, from text like "4 x 125 g"
--   own_brand(brands)    true for Hacendado, Dia, Carrefour...
--   size_label(grams, unit)  750 -> '750 g', 1200 -> '1.2 kg', or ml and l for drinks


-- 1. Mercadona's shelf, one row per barcode. Prices are Madrid's, from the
--    day before, and price_per_unit_safe has passed the cross-check in
--    supermarkets.py (a price that failed it is NULL here, never a saving).
CREATE OR REPLACE TEMP TABLE mercadona AS
SELECT ean                 AS barcode,
       sku,
       name                AS shop_name,
       brand               AS shop_brand,
       ingredients         AS shop_ingredients,
       price_eur           AS shop_price_eur,
       price_per_unit_safe AS shop_price_per_unit,
       unit                AS shop_unit,
       price_check, price_min_eur, price_max_eur,
       url                 AS shop_url,
       photo_url           AS shop_photo_url,
       captured_at         AS shop_price_date,
       category            AS shop_category,
       subcategory         AS shop_subcategory,
       legal_name, pack_grams, for_people
FROM shop
WHERE chain = 'mercadona' AND ean IS NOT NULL
QUALIFY row_number() OVER (PARTITION BY ean ORDER BY sku) = 1;


-- 2. The latest Spanish Open Prices observation for each barcode.
CREATE OR REPLACE TEMP TABLE observed AS
SELECT product_code                              AS barcode,
       CAST(price AS DOUBLE)                     AS op_price_eur,
       strftime(date, '%Y-%m-%d')                AS op_price_date,
       -- The store field is a full street address; the shop is its first part.
       trim(split_part(location_osm_display_name, ',', 1)) AS op_price_store
FROM open_prices
WHERE type = 'PRODUCT' AND currency = 'EUR' AND location_osm_address_country_code = 'ES'
  AND price > 0 AND date IS NOT NULL AND date <= current_date
  AND product_code IN (SELECT barcode FROM off)
QUALIFY row_number() OVER (PARTITION BY product_code
                           ORDER BY date DESC, created DESC NULLS LAST, id DESC) = 1;


-- 3. Open Food Facts products, with whatever price exists. Mercadona wins
--    over Open Prices: it is yesterday's shelf price, the other may be old.
CREATE OR REPLACE TEMP TABLE priced_off AS
SELECT off.*,
       m.* EXCLUDE (barcode, sku, pack_grams, for_people, shop_brand, shop_ingredients),
       m.barcode IS NOT NULL                      AS in_mercadona,
       h.price_first, h.price_changes, h.change_pct, h.first_seen,
       o.op_price_eur, o.op_price_date, o.op_price_store,
       coalesce(m.shop_price_eur, o.op_price_eur) AS price_eur,
       CASE WHEN m.barcode IS NOT NULL THEN
                CASE WHEN m.shop_unit IN ('kg', 'L') THEN m.shop_price_per_unit END
            WHEN o.op_price_eur IS NOT NULL AND grams(off.quantity) > 0 THEN
                o.op_price_eur * 1000.0 / grams(off.quantity)
       END                                        AS price_per_kilo,
       CASE WHEN m.barcode IS NOT NULL THEN m.shop_unit
            WHEN regexp_matches(off.quantity, '(?i)\d\s*(ml|cl|l|litros?)\b') THEN 'L'
            ELSE 'kg' END                         AS price_unit,
       CASE WHEN m.barcode IS NOT NULL THEN 'Mercadona'
            WHEN o.op_price_eur IS NOT NULL THEN 'Open Prices' END AS price_source,
       CASE WHEN m.barcode IS NOT NULL THEN 'Mercadona'
            ELSE o.op_price_store END             AS price_store,
       coalesce(m.shop_price_date, o.op_price_date) AS price_date,
       -- Mercadona's photo is a clean studio shot; Open Food Facts' is
       -- whatever a volunteer took. The shop's wins when there is one.
       coalesce(m.shop_photo_url, off.image_url)  AS photo_url,
       'Open Food Facts'                          AS data_source
FROM off
LEFT JOIN mercadona m USING (barcode)
LEFT JOIN history h ON h.chain = 'mercadona' AND h.sku = m.sku
LEFT JOIN observed o USING (barcode);


-- 4. Which of our 28 categories each Mercadona subcategory corresponds to,
--    learned from the products that are in both, and kept only when one
--    category takes at least 60% of them.
CREATE OR REPLACE TEMP TABLE subcategory_map AS
SELECT shop_subcategory, top_category
FROM (SELECT shop_subcategory, top_category, count(*) AS n,
             count(*) / sum(count(*)) OVER (PARTITION BY shop_subcategory) AS share
      FROM priced_off
      WHERE in_mercadona AND top_category <> ''
      GROUP BY shop_subcategory, top_category)
WHERE share >= 0.6
QUALIFY row_number() OVER (PARTITION BY shop_subcategory ORDER BY n DESC) = 1;


-- 5. Mercadona food that Open Food Facts does not have. The product itself
--    comes from Mercadona's listing, and data_source says so.
CREATE OR REPLACE TEMP TABLE mercadona_only AS
SELECT m.barcode,
       m.shop_name                                 AS product_name,
       coalesce(m.shop_brand, '')                  AS brands,
       coalesce(m.shop_ingredients, '')            AS ingredients_text,
       size_label(m.pack_grams, m.shop_unit)       AS quantity,
       coalesce(sm.top_category, '')               AS top_category,
       own_brand(coalesce(m.shop_brand, ''))       AS is_private_label,
       length(coalesce(m.shop_ingredients, '')) >= 8 AS has_ingredients,
       m.* EXCLUDE (barcode, sku, pack_grams, for_people, shop_brand, shop_ingredients),
       TRUE                                        AS in_mercadona,
       TRUE                                        AS sold_at_mercadona,
       h.price_first, h.price_changes, h.change_pct, h.first_seen,
       m.shop_price_eur                            AS price_eur,
       CASE WHEN m.shop_unit IN ('kg', 'L') THEN m.shop_price_per_unit END AS price_per_kilo,
       m.shop_unit                                 AS price_unit,
       'Mercadona'                                 AS price_source,
       'Mercadona'                                 AS price_store,
       m.shop_price_date                           AS price_date,
       m.shop_photo_url                            AS photo_url,
       'Mercadona (not in Open Food Facts)'        AS data_source
FROM mercadona m
LEFT JOIN subcategory_map sm USING (shop_subcategory)
LEFT JOIN history h ON h.chain = 'mercadona' AND h.sku = m.sku
WHERE m.for_people AND m.barcode NOT IN (SELECT barcode FROM off);


-- 6. Everything together, each product in a Mercadona aisle (in Spanish),
--    so the app can be browsed the way a shop is. For products Mercadona
--    does not sell, the aisle Mercadona uses most for that category.
CREATE OR REPLACE TEMP TABLE aisle_map AS
SELECT top_category, shop_category AS aisle
FROM priced_off
WHERE in_mercadona AND top_category <> ''
GROUP BY top_category, shop_category
QUALIFY row_number() OVER (PARTITION BY top_category ORDER BY count(*) DESC, shop_category) = 1;

CREATE OR REPLACE TEMP TABLE catalogue AS
SELECT u.*,
       coalesce(u.shop_category, a.aisle)        AS aisle,
       CASE WHEN u.price_per_kilo IS NULL THEN NULL ELSE u.price_unit END AS price_unit_checked
FROM (SELECT * FROM priced_off UNION ALL BY NAME SELECT * FROM mercadona_only) u
LEFT JOIN aisle_map a USING (top_category);
