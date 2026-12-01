# Wine database audit

Run 2026-11-30 12:35:53 on `wines.db` (read-only).

## 1. Size and wine identities

| measure | count |
|---|---|
| wines | 193,327 |
| rows_wineries | 73,369 |
| rows_regions | 2,987 |
| rows_grapes | 1,049 |
| rows_wine_vintages | 2,269,512 |
| rows_wine_sources | 254,242 |
| rows_wine_aromas | 413,740 |
| rows_wine_prices | 123,660 |
| rows_wine_ratings | 231,588 |
| rows_user_ratings | 21,012,176 |
| identities_strict | 189,418 |
| identities_loose | 180,709 |

`identities_strict`: accent- and case-insensitive producer + name + color + style, any region. `identities_loose` also ignores Château/Domaine-type words, color words, and producer or region words inside the name, so it over-merges some genuinely different wines. The truth lies between.

Possible extra listings under the loose key: **12,618**; **8,234** share a distinctive (non-grape) name. See possible_duplicates.csv.

In **1,898** of those groups one listing has the tasting data and another has the user ratings (20+).

Producers stored under more than one name (e.g. Miraval / Château Miraval): **2,151** (candidates; same core name in one country).

Sources per wine:

| sources | wines | share |
|---|---|---|
| X-Wines | 84,848 | 43.9% |
| Wine Enthusiast | 66,940 | 34.6% |
| Wine Information (Kaggle) | 16,594 | 8.6% |
| Wine Enthusiast,X-Wines | 9,828 | 5.1% |
| Vivino | 6,345 | 3.3% |
| Wine Information (Kaggle),X-Wines | 2,133 | 1.1% |
| Vivino,X-Wines | 1,774 | 0.9% |
| James Suckling | 1,205 | 0.6% |
| Wine Information (Kaggle),Wine Enthusiast | 1,146 | 0.6% |
| Wine Information (Kaggle),Wine Enthusiast,X-Wines | 1,088 | 0.6% |
| Wine Enthusiast,Vivino,X-Wines | 393 | 0.2% |
| Wine Enthusiast,Vivino | 295 | 0.2% |


## 2. Distributions

| color | wines | share |
|---|---|---|
| Red | 107,986 | 55.9% |
| White | 66,118 | 34.2% |
| Rosé | 9,883 | 5.1% |
| (missing) | 9,319 | 4.8% |
| Country | 11 | 0.0% |
| Orange | 5 | 0.0% |
| Blush | 5 | 0.0% |

| style | wines | share |
|---|---|---|
| (null = still, or unknown) | 174,504 | 90.3% |
| Sparkling | 14,566 | 7.5% |
| Dessert | 3,605 | 1.9% |
| Fortified | 652 | 0.3% |

| country | wines | share |
|---|---|---|
| United States | 45,284 | 23.4% |
| France | 45,181 | 23.4% |
| Italy | 31,630 | 16.4% |
| Spain | 12,619 | 6.5% |
| Chile | 8,912 | 4.6% |
| Portugal | 8,415 | 4.4% |
| Australia | 7,367 | 3.8% |
| Germany | 6,393 | 3.3% |
| Argentina | 6,337 | 3.3% |
| South Africa | 4,462 | 2.3% |
| Austria | 4,020 | 2.1% |
| New Zealand | 2,574 | 1.3% |
| Brazil | 1,563 | 0.8% |
| (missing) | 1,197 | 0.6% |
| Canada | 1,040 | 0.5% |

| region (flat; no appellation level) | wines | share |
|---|---|---|
| Champagne | 5,105 | 2.6% |
| Napa Valley | 4,464 | 2.3% |
| Mendoza | 4,016 | 2.1% |
| California | 3,917 | 2.0% |
| Bourgogne | 2,825 | 1.5% |
| Toscana | 2,698 | 1.4% |
| Alsace | 2,585 | 1.3% |
| Bordeaux | 2,487 | 1.3% |
| Rioja | 2,362 | 1.2% |
| Columbia Valley (WA) | 2,176 | 1.1% |
| Russian River Valley | 2,097 | 1.1% |
| Douro | 2,019 | 1.0% |
| Paso Robles | 1,907 | 1.0% |
| Veneto | 1,658 | 0.9% |
| Willamette Valley | 1,550 | 0.8% |
| Sonoma County | 1,454 | 0.8% |
| Mosel | 1,433 | 0.7% |
| Ribera del Duero | 1,287 | 0.7% |
| Marlborough | 1,267 | 0.7% |
| Stellenbosch | 1,260 | 0.7% |

| grape | wines | share |
|---|---|---|
| Cabernet Sauvignon | 25,036 | 13.0% |
| Chardonnay | 22,025 | 11.4% |
| Pinot Noir | 21,119 | 10.9% |
| Merlot | 17,024 | 8.8% |
| Syrah | 16,965 | 8.8% |
| Cabernet Franc | 8,388 | 4.3% |
| Grenache | 8,101 | 4.2% |
| Sauvignon Blanc | 7,990 | 4.1% |
| Riesling | 7,329 | 3.8% |
| Malbec | 6,313 | 3.3% |
| Sangiovese | 5,909 | 3.1% |
| Tempranillo | 5,440 | 2.8% |
| Mourvèdre | 3,604 | 1.9% |
| Pinot Gris | 3,545 | 1.8% |
| Zinfandel | 3,310 | 1.7% |
| Petit Verdot | 3,206 | 1.7% |
| Nebbiolo | 2,832 | 1.5% |
| Touriga Nacional | 2,828 | 1.5% |
| Viognier | 2,650 | 1.4% |
| Glera | 2,001 | 1.0% |

Vintage rows: 2,269,512, of which only **116,848** (5.1%) carry a tasting note; the rest are mostly X-Wines' lists of years, not data about those years.

| reviewed vintage | rows | share |
|---|---|---|
| <=1999 | 1,703 | 1.5% |
| 2000-04 | 4,075 | 3.5% |
| 2005-09 | 32,000 | 27.4% |
| 2010-14 | 65,186 | 55.8% |
| 2015-17 | 12,261 | 10.5% |
| 2018-20 | 156 | 0.1% |
| 2021+ | 1,467 | 1.3% |
| no year | 0 | 0.0% |

| average USD price | wines | share of priced |
|---|---|---|
| <$10 | 1,989 | 2.6% |
| $10-15 | 10,662 | 14.0% |
| $15-20 | 13,029 | 17.1% |
| $20-30 | 18,475 | 24.2% |
| $30-50 | 18,348 | 24.0% |
| $50-100 | 11,231 | 14.7% |
| $100+ | 2,567 | 3.4% |


## 3. Attribute coverage

| attribute | all (193,327) | Red (107,986) | White (66,118) | Rosé (9,883) | recommendable (73,049) |
|---|---|---|---|---|---|
| producer | 99.9% | 99.9% | 99.9% | 100.0% | 99.7% |
| region | 99.4% | 99.5% | 99.4% | 99.4% | 99.4% |
| country | 99.4% | 99.5% | 99.4% | 99.4% | 99.4% |
| color (valid value) | 95.2% | 100.0% | 100.0% | 100.0% | 94.1% |
| color stated by a source | 71.2% | 74.6% | 71.5% | 100.0% | 38.7% |
| grapes | 90.6% | 92.2% | 91.4% | 74.2% | 85.9% |
| grape percentages | 37.5% | 36.0% | 43.2% | 31.5% | 12.2% |
| real blend percentages (2+ grapes) | 0.1% | 0.1% | 0.0% | 0.0% | 0.2% |
| tasting note | 42.1% | 42.6% | 40.5% | 37.6% | 100.0% |
| 2+ tasting notes | 11.8% | 12.6% | 11.2% | 8.1% | 30.7% |
| any aroma | 41.0% | 41.4% | 39.7% | 35.7% | 100.0% |
| 2+ aromas (can be recommended) | 37.8% | 38.1% | 37.3% | 29.3% | 100.0% |
| 5+ aromas | 19.5% | 21.1% | 18.4% | 8.5% | 51.6% |
| body | 66.0% | 68.0% | 65.0% | 64.7% | 28.2% |
| acidity | 70.3% | 68.2% | 74.2% | 75.8% | 37.9% |
| tannin | 24.3% | 35.1% | 10.0% | 8.0% | 34.1% |
| sweetness | 12.6% | 13.2% | 12.6% | 7.5% | 6.9% |
| finish | 4.9% | 4.9% | 5.2% | 2.4% | 12.5% |
| alcohol | 58.1% | 59.5% | 57.6% | 59.5% | 16.0% |
| food pairing | 53.6% | 52.7% | 55.7% | 59.3% | 15.1% |
| USD price | 39.5% | 40.2% | 37.8% | 34.9% | 94.5% |
| critic score | 42.1% | 42.6% | 40.5% | 37.6% | 100.0% |
| user rating | 55.5% | 54.9% | 57.6% | 62.1% | 15.3% |
| 20+ user ratings | 43.5% | 45.0% | 43.1% | 44.2% | 14.3% |
| closure | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |

By single source (wines coming only from that source):

| source only | wines | 2+ aromas | body | acidity | tannin | sweetness | alcohol | grapes | USD | user rating |
|---|---|---|---|---|---|---|---|---|---|---|
| Wine Enthusiast | 66,940 | 89% | 12% | 25% | 31% | 4% | 0% | 81% | 94% | 0% |
| X-Wines | 84,848 | 0% | 100% | 100% | 0% | 0% | 100% | 100% | 0% | 100% |
| Wine Information (Kaggle) | 16,594 | 0% | 100% | 100% | 100% | 100% | 66% | 95% | 0% | 0% |
| Vivino | 6,345 | 0% | 0% | 0% | 0% | 0% | 0% | 31% | 0% | 100% |
| James Suckling | 1,205 | 97% | 70% | 28% | 48% | 3% | 0% | 66% | 60% | 0% |

Winemaking has no columns (no oak, fermentation, aging, residual sugar or certification). Share of tasting notes whose text mentions it:

| mention | notes | of notes | of all wines |
|---|---|---|---|
| oak / barrel | 20,386 | 16.7% | 8.6% |
| stainless steel | 1,994 | 1.6% | 1.0% |
| malolactic | 181 | 0.1% | 0.1% |
| lees | 584 | 0.5% | 0.3% |
| organic / biodynamic | 1,136 | 0.9% | 0.5% |
| whole cluster | 231 | 0.2% | 0.1% |
| skin contact / maceration | 155 | 0.1% | 0.1% |
| ferment* | 1,942 | 1.6% | 0.9% |


## 4. Invalid and inconsistent values

| issue | count |
|---|---|
| color not a color: Country | 11 |
| color not a color: Blush | 5 |
| region: non-Latin text | 16 regions / 28 wines |
| region: same name as a grape (check: some are real places) | 102 regions / 1,102 wines |
| region: unused | 27 regions / 0 wines |
| regions with a parent region | 0 |
| region types in use | 1 |
| wineries with non-Latin text | 403 |
| wine names containing a doubled color word (Red Red) | 268 |
| alcohol below 5% | 69 |
| alcohol above 20% | 85 |
| style missing or still (indistinguishable) | 174,504 |

Synonyms stored as two different grapes (the recommender treats them as unrelated):

| grape | wines | synonym | wines | wines listing both |
|---|---|---|---|---|
| Rolle | 115 | Vermentino | 606 | 1 |
| Trebbiano | 650 | Ugni blanc | 164 | 0 |
| Zinfandel | 3,310 | Primitivo | 1,066 | 9 |
| Tempranillo | 5,440 | Tinta Roriz | 1,380 | 0 |


## 5. Prices: historical or current?

| measure | value |
|---|---|
| price rows | 123,660 |
| with an observation date | 0 |
| with a retailer | 0 |
| USD rows | 111,810 |
| KRW rows (not used by the app) | 11,850 |
| USD rows for vintage 2017 or older | 107,422 (96.1%) |
| USD rows for vintage 2018 or newer | 1,169 (1.0%) |
| USD rows with no vintage | 3,219 |
| USD rows with a source link (scraped critic lists) | 1,213 |
| newest vintage among USD rows without a link | 2,017 |

| price type (only retail can be current) | rows |
|---|---|
| review | 110,597 |
| catalog | 11,850 |
| critic_average | 1,213 |

20,493 wines have 2+ USD prices; highest/lowest is >= 2x for **438** and >= 4x for **26** (bad prices or wrong merges; see price_spread.csv).

Of 73,049 recommendable wines, **1,466** (2.0%) have a review of a 2018+ vintage.


## 6. Reliability of structure attributes and merges

Agreement between sources on the same wine (r: 1 = same ordering of wines, 0 = unrelated):

| attribute | compared | wines | correlation r | mean difference |
|---|---|---|---|---|
| body | X-Wines vs Wine Information | 3,468 | 0.45 | 0.69 |
| body | X-Wines vs review text | 2,103 | 0.33 | 0.70 |
| body | Wine Information vs review text | 497 | 0.32 | 0.65 |
| body | review text: two reviews of one wine | 1,025 | 0.44 | 0.38 |
| acidity | X-Wines vs Wine Information | 3,468 | 0.05 | 0.68 |
| acidity | X-Wines vs review text | 3,506 | 0.02 | 0.29 |
| acidity | Wine Information vs review text | 744 | 0.06 | 0.66 |
| acidity | review text: two reviews of one wine | 2,872 | 0.05 | 0.22 |
| tannin | Wine Information vs review text | 1,096 | 0.14 | 0.79 |
| tannin | review text: two reviews of one wine | 5,743 | 0.13 | 0.77 |
| sweetness | Wine Information vs review text | 47 | 0.19 | 0.88 |
| sweetness | review text: two reviews of one wine | 346 | 0.55 | 0.38 |

X-Wines rates acidity 'High' for 79% of its wines, so it barely separates wines.

15,851 X-Wines records share a wine with another record. **248** (1.6%) carry a distinctive word missing from that wine's name, so they may be a different wine (candidates; see suspect_merges.csv).

Wines holding 2+ X-Wines records: 122.

X-Wines calls 72,475 wines 100% varietal, but 1,145 of them (1.6%) hold several grapes after merging: compositions from different sources (or wrong merges) are pooled.


## 7. Is there enough for content-based recommendations?

| tier | wines | share | Red | White | Rosé |
|---|---|---|---|---|---|
| A: color, region, grapes + 5+ aromas | 32,453 | 16.8% | 20,767 | 11,189 | 496 |
| B: color, region, grapes + 2-4 aromas | 26,662 | 13.8% | 15,090 | 10,675 | 896 |
| C: color, region, grapes, no usable aromas | 107,497 | 55.6% | 63,305 | 38,274 | 5,918 |
| D: missing color, region or grapes | 26,715 | 13.8% | 8,824 | 5,980 | 2,573 |

all rosé: 9,883 wines, 2,893 recommendable (29.3%), 3,447 priced, 4,365 with 20+ user ratings, 1 recommendable with a 2018+ review.

Provence-named rosé: 793 wines, 364 recommendable (45.9%), 456 priced, 321 with 20+ user ratings, 0 recommendable with a 2018+ review.

Of the 1,000 wines with the most user ratings, only **370** can be recommended.

Same-wine test: one review of a wine searches all wines' *other* reviews (same color; grape, place and producer names hidden). Information that identified a wine's taste would put its other review near the top. Reviews of different vintages legitimately differ.

| color | compared on | wines | aroma overlap of two reviews | found in top 10 | by chance | median position (0% best, 50% chance) |
|---|---|---|---|---|---|---|
| Red | aromas | 13,619 | 0.12 | 1.0% | 0.1% | 42% |
| Red | review words | 13,619 | 0.12 | 3.0% | 0.1% | 18% |
| Red | both (average) | 13,619 | 0.12 | 1.5% | 0.1% | 23% |
| White | aromas | 7,401 | 0.14 | 1.9% | 0.1% | 32% |
| White | review words | 7,401 | 0.14 | 4.3% | 0.1% | 16% |
| White | both (average) | 7,401 | 0.14 | 2.3% | 0.1% | 22% |
| Rosé | aromas | 796 | 0.12 | 6.5% | 1.3% | 53% |
| Rosé | review words | 796 | 0.12 | 12.9% | 1.3% | 18% |
| Rosé | both (average) | 796 | 0.12 | 9.2% | 1.3% | 23% |


## 8. Benchmark: coverage or ranking?

Query: **Château d'Esclans Whispering Angel** = wine 12099. Sources: Wine Information (Kaggle),Wine Enthusiast,X-Wines (13 records, 10 notes). Body 3.0, acidity 2.0, tannin 2.0, sweetness 1.0, alcohol 12.5. Average of 9 undated prices $21.44 ($20-25); newest reviewed vintage 2016.

Grapes stored: Syrah, Grenache, Cinsault, Vermentino, Rolle. X-Wines records attached: 111397 = Whispering Angel Rosé; 111921 = The Palm Whispering Angel Rosé.

| expected wine | listings | with tasting data | verdict | rank by score | rank, flavor only | rank in its slot type | similarity | app shows it at |
|---|---|---|---|---|---|---|---|---|
| Château Miraval Rosé | 4 | 2 | RANKING: considered, ranked too low | 637 | 685 | region #150 | 0.178 | no |
| M de Minuty Rosé | 4 | 2 | RANKING: considered, ranked too low | 527 | 469 | region #134 | 0.191 | no |
| The Beach by Whispering Angel | 0 | 0 | COVERAGE: not in database (related wines exist) |  |  |  |  | no |
| Château Roubine R de Roubine Rosé | 1 | 1 | RETURNED in top 10 | 2 | 10 | region #1 | 0.418 | top 5 |
| AIX Rosé | 3 | 2 | RANKING: considered, ranked too low | 350 | 390 | region #102 | 0.217 | no |
| Peyrassol La Croix Rosé | 0 | 0 | COVERAGE: not in database (related wines exist) |  |  |  |  | no |
| Domaines Ott BY.OTT Rosé | 1 | 0 | COVERAGE: present, but no tasting data, so never considered |  |  |  |  | no |

Ranks are out of 2,844 considered wines (358 same-region, 29 grape-only, 2,457 taste). A 10-wine list has 4 local slots (normally 2 region + 2 grape) and 6 taste slots.

| benchmark | role | id | producer | name | sources | notes | aromas | profile | rank | user ratings |
|---|---|---|---|---|---|---|---|---|---|---|
| Château Miraval Rosé | match | 51,850 | Château Miraval | Rosé | Wine Enthusiast | 1 | 2 | own | 2,301.00 | 0 |
| Château Miraval Rosé | match | 66,376 | Château Miraval | Miraval Rosé | Wine Enthusiast | 1 | 2 | own | 637.00 | 0 |
| Château Miraval Rosé | match | 120,236 | Miraval | Côtes de Provence Rosé | X-Wines | 0 | 0 | variety+country |  | 5,876 |
| Château Miraval Rosé | match | 12,014 | Famille Perrin | MIRAVAL | Wine Information (Kaggle) | 0 | 0 | variety+country |  | 0 |
| M de Minuty Rosé | match | 45,620 | Château Minuty | M de Minuty Rosé | Wine Enthusiast | 1 | 2 | own | 527.00 | 0 |
| M de Minuty Rosé | match | 50,698 | Château Minuty | Cuvée M de Minuty Rosé | Wine Enthusiast | 1 | 3 | own | 1,128.00 | 0 |
| M de Minuty Rosé | match | 99,572 | Château Minuty | Cuvée M Minuty Rosé | Wine Enthusiast | 1 | 0 | variety+region |  | 0 |
| M de Minuty Rosé | match | 120,249 | Minuty | M Rosé | X-Wines | 0 | 0 | variety+region |  | 4,755 |
| The Beach by Whispering Angel | related | 20,735 | Château d'Esclans | The Palm by Whispering Angel | Wine Information (Kaggle) | 0 | 0 | variety+country |  | 0 |
| Château Roubine R de Roubine Rosé | match | 42,023 | Château Roubine | R de Roubine Rosé | Wine Enthusiast,X-Wines | 3 | 3 | own | 2.00 | 146 |
| AIX Rosé | match | 70,922 | Domaine Saint-Aix | Aix Rosé | Wine Enthusiast | 1 | 2 | own | 1,595.00 | 0 |
| AIX Rosé | match | 80,651 | Maison Saint Aix | Aix Rosé | Wine Enthusiast | 2 | 2 | own | 350.00 | 0 |
| AIX Rosé | match | 120,298 | Maison Saint Aix | Rosé | X-Wines | 0 | 0 | variety+region |  | 2,816 |
| Peyrassol La Croix Rosé | related | 27,885 | Commanderie de Peyrassol | Rosé | Wine Enthusiast | 1 | 4 | own | 293.00 | 0 |
| Peyrassol La Croix Rosé | related | 42,021 | Chateau Peyrassol | Commanderie de Peyrassol Rosé | Wine Enthusiast | 1 | 1 | variety+region |  | 0 |
| Peyrassol La Croix Rosé | related | 57,577 | Chateau Peyrassol | Rosé | Wine Enthusiast | 2 | 4 | own | 62.00 | 0 |
| Peyrassol La Croix Rosé | related | 121,271 | Peyrassol | Cuvée des Commandeurs Côtes de Provence Rosé | X-Wines | 0 | 0 | variety+country |  | 465 |
| Peyrassol La Croix Rosé | related | 122,483 | Peyrassol | Chateau Peyrassol Côtes de Provence Rosé | X-Wines | 0 | 0 | color |  | 271 |
| Peyrassol La Croix Rosé | related | 122,579 | Peyrassol | Réserve des Templiers Côtes de Provence | X-Wines | 0 | 0 | variety+region |  | 263 |
| Peyrassol La Croix Rosé | related | 126,209 | Peyrassol | #Lou Côtes de Provence | X-Wines | 0 | 0 | variety+country |  | 107 |
| Peyrassol La Croix Rosé | related | 126,812 | Peyrassol | Le Clos Peyrassol Côtes de Provence Rosé | X-Wines | 0 | 0 | color |  | 96 |
| Domaines Ott BY.OTT Rosé | match | 16,679 | Domaines Ott | BY OTT Rose | Wine Information (Kaggle),X-Wines | 0 | 0 | variety+region |  | 1,587 |

What the app returns now:

| wine | region | similarity | match | price |
|---|---|---|---|---|
| Tussock Jumper 2016 Grenache Rosé (Vin de France) | Vin de France | 0.42 | Similar taste | Past price about $12 (2016 vintage; not current) |
| Château Roubine 2016 R de Roubine Rosé (Côtes de Provence) | Cotes de Provence | 0.42 | Same region & grape: Cotes de Provence, Cinsault, Grenache | Past price about $15 (2014-2016 vintages; not current) |
| Domaine du Clos du Fief 2014 Fleur de Gamay Rosé (Beaujolais-Villages) | Beaujolais-Villages | 0.41 | Similar taste | Past price about $15 (2014 vintage; not current) |
| Château de Lancyre 2016 Le Rosé (Coteaux du Languedoc Pic Saint Loup) | Coteaux du Languedoc Pic Saint Loup | 0.39 | Shares grape: Cinsault, Grenache | Past price about $18 (2015-2016 vintages; not current) |
| José Maria da Fonseca 2013 Periquita Rosé (Península de Setúbal) | Península de Setúbal | 0.40 | Similar taste | Past price about $11 (2013-2015 vintages; not current) |
| DFJ Vinhos 2008 Grand'Arte Rosé Touriga Nacional (Estremadura) | Estremadura | 0.40 | Similar taste | Past price about $13 (2008 vintage; not current) |
| Domaine de la Sanglière 2016 La Riviera Rosé (Côtes de Provence) | Cotes de Provence | 0.37 | Same region: Cotes de Provence | Past price about $17 (2013-2016 vintages; not current) |
| Quai de la Lune 2014 Rosé (Bordeaux Rosé) | Bordeaux Rosé | 0.40 | Similar taste | Past price about $11 (2014-2015 vintages; not current) |
| Château du Donjon 2016 Rosé (Minervois) | Minervois | 0.30 | Shares grape: Cinsault, Grenache | Past price about $15 (2014-2016 vintages; not current) |
| Domaine du Petit Clocher 2016 Rosé de Loire | Rosé de Loire | 0.38 | Similar taste | Past price about $14 (2016 vintage; not current) |

Similarity at rank 1 / 10 / 100: 0.419 / 0.376 / 0.296.


## Changes since 2026-11-30 11:59:05

No measured changes.
