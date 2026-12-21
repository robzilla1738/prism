import csv
from collections import defaultdict
from statistics import median

data = defaultdict(dict)
with open("prism.csv") as f:
    for r in csv.DictReader(f):
        assert r["roundtrip_ok"] == "true"
        data[r["codec"]][r["file"]] = (int(r["out_bytes"]), float(r["enc_med_ms"]), float(r["dec_med_ms"]))
samples = defaultdict(list)
with open("zipnn.csv") as f:
    for r in csv.DictReader(f):
        if int(r["round"]):
            samples[r["file"]].append(r)
for name, rows in samples.items():
    assert len(rows) == 3 and len(set(r["out_bytes"] for r in rows)) == 1
    data["ZipNN"][name] = (int(rows[0]["out_bytes"]), median(float(r["enc_ms"]) for r in rows), median(float(r["dec_ms"]) for r in rows))
assert len(samples) == 10 and len(data) == 3
raw = sum(int(rows[0]["raw_bytes"]) for rows in samples.values())
for codec, files in data.items():
    assert files.keys() == samples.keys()
    size, enc, dec = map(sum, zip(*files.values()))
    print(codec, size, round(100*(1-size/raw),3), round(raw/enc/1000,2), round(raw/dec/1000,2))
print("Prism wins vs ZipNN in size, encoding, decoding")
print([sum(data["v7:auto"][name][i] < data["ZipNN"][name][i] for name in samples) for i in range(3)])
for name in samples:
    print(name, "Prism minus ZipNN bytes", data["v7:auto"][name][0]-data["ZipNN"][name][0])
