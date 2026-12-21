"""Run against the files pinned by Prism phase9-checkpoint holdout-v4."""
import csv
import json
import sys
import hashlib
import collections
from pathlib import Path
from time import perf_counter
from zipnn import ZipNN

types = {"F32":"float32", "BF16":"bfloat16", "F16":"float16"}
folder = Path(sys.argv[1])
writer = csv.writer(sys.stdout)
writer.writerow(["file","dtype","round","raw_bytes","out_bytes","enc_ms","dec_ms","sha256"])
with open("tensors.tsv") as manifest:
    for row in csv.DictReader(manifest, delimiter="\t"):
        raw = (folder / row["file"]).read_bytes()
        if hashlib.sha256(raw).hexdigest() != row["sha256"]:
            raise ValueError(row["file"])
        header = json.loads(raw[8:8 + int.from_bytes(raw[:8],"little")])
        sizes = collections.Counter()
        for name, info in header.items():
            if name != "__metadata__":
                start, stop = info["data_offsets"]
                sizes[info["dtype"]] += stop - start
        dtype = types[sizes.most_common(1)[0][0]]
        encoder = ZipNN(input_format="byte", bytearray_dtype=dtype, threads=1)
        decoder = ZipNN(threads=1)
        for i in range(int(sys.argv[2]) + 1):
            source = memoryview(raw).tobytes()  # ZipNN rearranges the input buffer in place.
            begin = perf_counter()
            packed = encoder.compress(source)
            middle = perf_counter()
            restored = decoder.decompress(packed)
            end = perf_counter()
            if restored != raw:
                raise ValueError(f"Roundtrip failed: {row['file']}")
            writer.writerow([row["file"],dtype,i,len(raw),len(packed),1000*(middle-begin),1000*(end-middle),row["sha256"]])
            del restored, packed, source
        del raw
