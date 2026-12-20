# Environment Agency rainfall, 2024

Contains Environment Agency information licensed under the [Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/).

We requested the [first five 15-minute rainfall measures](https://environment.data.gov.uk/hydrology/id/measures.json?parameter=rainfall&period=900&_limit=5) from the [Hydrology API](https://environment.data.gov.uk/hydrology/doc/reference). In the original response order, we used the first two stations for development and reserved the next three for evaluation. We selected no station or date based on rainfall activity. This is a convenience sample from one provider. The holdout tests transfer to different gauges using the same schema.

For each measure we requested all of calendar year 2024, sorted by dateTime, with a limit of 40,000 rows. The [manifest](manifest.tsv) pins the five URLs and SHA-256 digests because discovery order and historical records can change. Two downloads matched byte for byte. Each benchmark input is the complete CSV response, including the header, repeated measure URI, timestamps, dates, rainfall totals in millimetres, completeness, quality and qcode. Repeated metadata and frequent zeros contribute to compression. Results describe whole CSV exports and cannot establish compression of numeric readings alone.

The development and holdout labels refer to the [original table experiment](README.md). All five files were already known in the [later speed study](../speed/METHOD.md). They do not constitute a fresh holdout for that study.

## Source checks

All five files contain 35,136 records plus the header. Each has a numeric value every 15 minutes from January 1 at 00:00 through December 31 at 23:45. We retained all flags. The Incomplete column counts a separate field that can overlap any quality category.

| Split | Gauge | File | Bytes | Zero | Good | Suspect | Unchecked | Incomplete |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Development | Ulpha Duddo | rain-589359.csv | 6,666,234 | 30,769 | 26,892 | 8,244 | 0 | 364 |
| Development | Cosford | rain-435510.csv | 6,640,788 | 32,909 | 35,136 | 0 | 0 | 7 |
| Holdout | Coalburn Whitehill | rain-603111.csv | 6,641,199 | 31,300 | 35,054 | 0 | 82 | 8 |
| Holdout | Colliford | rain-376412.csv | 6,641,328 | 30,695 | 34,953 | 183 | 0 | 3 |
| Holdout | Easby | rain-031555.csv | 6,660,313 | 32,868 | 28,632 | 6,504 | 0 | 14 |

Run from the repository root to reproduce the checks.

```sh
python3 lab/realworld/production/fetch.py target/field-fresh
python3 -c '
import csv
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

with Path("lab/realworld/production/manifest.tsv").open() as manifest:
    files = [Path("target/field-fresh") / row["file"]
             for row in csv.DictReader(manifest, delimiter="\t")
             if row["file"].startswith("rain-")]
assert len(files) == 5
for path in files:
    with path.open(newline="") as source:
        rows = list(csv.DictReader(source))
    assert len(rows) == 35136
    for i, row in enumerate(rows):
        expected = datetime(2024, 1, 1) + timedelta(minutes=15 * i)
        assert row["dateTime"] == expected.isoformat()
    zeros = sum(float(row["value"]) == 0 for row in rows)
    quality = Counter(row["quality"] for row in rows)
    incomplete = sum(row["completeness"] == "Incomplete" for row in rows)
    print(path.name, path.stat().st_size, zeros, quality, incomplete)
'
```
