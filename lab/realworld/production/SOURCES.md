# Benchmark input provenance

From the repository root, run `python3 lab/realworld/production/fetch.py target/field-fresh`. This requires only Python's standard library. The [manifest](manifest.tsv) records each output filename, SHA-256 of its exact benchmark bytes, public URL and ZIP member (`-` for a direct response). The script verifies new downloads before saving them and rechecks existing files without overwriting them. A changed source or cache fails the run. Retain the verified cache for repeat measurements because upstream data can change.

The repository contains the download instructions and hashes. The original data stays under `target/`. Each input is a complete published file or a complete API response for the stated query. Headers, encoding markers, missing values, row order, whitespace and line endings are preserved. Different stations or products from a single provider share a format, so they do not count as separate independent data sources.

The [original benchmark](README.md) used all 18 files below. The [speed follow-up](../speed/METHOD.md) reuses them and adds six files from three more NOAA stations with a [separate manifest](../speed/manifest.tsv).

## Environment Agency rainfall

The [five 2024 gauge exports](RAIN.md) contain 15-minute rainfall readings, timestamps, measure identifiers and quality flags. The source notes include station selection, record counts and licence attribution.

## Public transit schedules

The French national transport portal archives the following feeds under [Licence Ouverte 2.0](https://ia.numerique.gouv.fr/licence-ouverte-open-licence/). Both inputs are full GTFS `stop_times.txt` members renamed to `.csv`. These records describe scheduled service, not vehicle tracking.

- [SUB Nancy](https://transport.data.gouv.fr/datasets/fr-200052264-t0039-0000-1?locale=fr), Syndicat Mixte des Transports Suburbains de Nancy, archived November 20, 2026. `nancy.csv` contains 112,372 records and retains the UTF-8 byte order mark.
- [Ycéo, Saint-Nazaire Agglomération](https://transport.data.gouv.fr/datasets/yceo-arrets-horaires-et-lignes-urbaines-et-scolaires-gtfs-1?locale=fr), CARENE, published through Mecatran, archived December 20, 2026. `yceo.csv` contains 95,626 records.

## Observational research datasets

Both datasets are distributed by the UCI Machine Learning Repository under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

- Hadi Fanaee-T (2013), [Bike Sharing](https://doi.org/10.24432/C5W894). `hour.csv` is the hourly Capital Bikeshare rental series with weather and calendar variables for 2011–2012. These are aggregated counts.
- S. Chen (2015), [Beijing PM2.5](https://doi.org/10.24432/C5JS49). `PRSA_data_2010.1.1-2014.12.31.csv` combines hourly US Embassy particulate measurements with airport meteorological data for 2010–2014.

## NOAA public data

These are US federal data products. [NOAA's public information guidance](https://verification.nws.noaa.gov/services/public/disclaimer.aspx) describes government information as public domain unless marked otherwise. Credit the issuing NOAA programs. The benchmark measures file compression only.

### Weather

[NOAA NCEI, US Climate Reference Network](https://www.ncei.noaa.gov/access/crn/products.html), Hourly02, Aleknagik 1 NNE, Alaska, 2023. The complete fixed-width station file includes observations, quality flags and calculated fields. See [Diamond et al. (2013)](https://doi.org/10.1175/BAMS-D-12-00170.1) and [Bell et al. (2013)](https://doi.org/10.1175/JHM-D-12-0146.1).

### Coastal water levels

[NOAA CO-OPS Data API](https://api.tidesandcurrents.noaa.gov/api/prod/), January 1–31, 2024 inclusive, GMT, metric units, mean lower low water datum. Every station has two separate CSV responses.

- `*-predictions.csv` contains one-minute **predicted tides**. NOAA generated these values. They are not measurements.
- `*-water_level.csv` contains six-minute **observed water levels** with the published flags. Quality labels refer to the pinned responses.

| Station metadata | Water-level quality |
|---|---|
| [8518750, The Battery, NY](https://api.tidesandcurrents.noaa.gov/mdapi/prod/webapi/stations/8518750.json) | Verified (`v`) |
| [8771450, Galveston Pier 21, TX](https://api.tidesandcurrents.noaa.gov/mdapi/prod/webapi/stations/8771450.json) | Verified (`v`) |
| [9414290, San Francisco, CA](https://api.tidesandcurrents.noaa.gov/mdapi/prod/webapi/stations/9414290.json) | Preliminary (`p`) |

## Toronto airport hourly weather, 2024

Environment and Climate Change Canada publishes [hourly National Climate Archive observations](https://api.weather.gc.ca/collections/climate-hourly?f=html) through MSC GeoMet. We chose [Toronto Pearson airport](https://climate.weather.gc.ca/climate_normals/results_1991_2020_e.html?climate_id=6158731), station TORONTO INTL A (6158731), for a separate provider and schema after the codec was frozen. We did no compression screening.

The [manifest](manifest.tsv) gives the exact URL and SHA-256 digest. The request selects one station and the full 2024 local calendar year, ordered by LOCAL_DATE. The response has 8,783 records, below the 10,000 row limit. Of 8,784 possible hours, only August 29 at 18:00 local standard time is absent. The file preserves every byte of the response, including the header, empty fields, repeated coordinates, meteorological readings, flags and bilingual descriptions. No missing readings were filled.

The 41-column CSV is 2,177,421 bytes. This example tests one station and year. Historical observations may be revised, so check the digest before comparing results.

## Montréal–Trudeau hourly weather, 2024

After reviewing Toronto results, we selected [Montréal–Trudeau](https://climate.weather.gc.ca/climate_normals/results_1991_2020_e.html?climate_id=7025251) as a second airport before measuring compression on this file. This checks transfer to another station within the same provider and schema. Toronto is development data for this comparison.

The [Environment and Climate Change Canada hourly observations](https://api.weather.gc.ca/collections/climate-hourly?f=html) query differs from Toronto only in climate identifier. The [manifest](manifest.tsv) pins the complete CSV response by URL and SHA-256. Station 7025251 appears as MONTREAL INTL A in this export. We used all 41 columns, including flags, empty fields and bilingual descriptions, with the original header and row endings.

The response has 2,214,017 bytes and 8,764 distinct observations in ascending order by local time. It spans January 1 at 00:00 through December 31 at 23:00, below the 10,000 row cap. Twenty of the year's 8,784 hourly slots are absent upstream. No gaps were filled. Network requests can time out, and historical records may be revised. Verify the digest before comparing results.
