# Benchmark input provenance

From the repository root, run `python3 lab/realworld/production/fetch.py target/field-fresh`. This requires only Python's standard library. The [manifest](manifest.tsv) records each output filename, SHA-256 of its exact benchmark bytes, public URL and ZIP member (`-` for a direct response). The script verifies new downloads before saving them and rechecks existing files without overwriting them. A changed source or cache fails the run. Retain the verified cache for repeat measurements because upstream data can change.

The repository contains the download instructions and hashes. The original data stays under `target/`. Each input is a complete published file or a complete API response for the stated query. Headers, encoding markers, missing values, row order, whitespace and line endings are preserved. Different stations or products from a single provider share a format, so they do not count as separate independent data sources.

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
