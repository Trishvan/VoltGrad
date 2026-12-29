"""Build the byte files of the transformer study from one FineWeb-Edu shard.

Input: sample/10BT/013_00000.parquet of HuggingFaceFW/fineweb-edu
       (sha256 b393f51fefab26cd...32de; 182,101 documents).
Output: fw_tune.u8, fw_test.u8, fw_train.u8 in the output folder.

The first 122,880 documents are shuffled with numpy.random.default_rng(0).permutation, and each
document is written as its UTF-8 bytes followed by one zero byte. The first 1,500 shuffled
documents form fw_tune (used to choose the learning rate and bit settings), the next 1,500
fw_test (used only for the reported results) and the remaining 119,880 fw_train.

python prepare_fineweb.py 013_00000.parquet outdir      (needs numpy and pyarrow)
"""
import hashlib
import os
import sys

import numpy as np
import pyarrow.parquet as pq

N, NTUNE, NTEST = 122880, 1500, 1500
SHA = {"fw_tune.u8": "300773d9e980b43dc5ec8d44d93f7f04b7b19ac2af1a83c2e6bdc4ffebdc5e9d",
       "fw_test.u8": "0ca09eabe1e7f5e9e8ce98388734af74fbbcb138e0a98dd8aecab8d9aba638b5",
       "fw_train.u8": "151af5958eb61c19265280441773501a57eb9bb5f296b889d87e446e142c4941"}


def main(src, out):
    os.makedirs(out, exist_ok=True)
    text = pq.read_table(src, columns=["text"]).column("text")
    docs = text.slice(0, N).to_pylist()
    order = np.random.default_rng(0).permutation(N)
    parts = {"fw_tune.u8": order[:NTUNE], "fw_test.u8": order[NTUNE:NTUNE + NTEST], "fw_train.u8": order[NTUNE + NTEST:]}
    ok = True
    for name, idx in parts.items():
        h = hashlib.sha256()
        with open(os.path.join(out, name), "wb") as f:
            for i in idx:
                b = docs[i].encode("utf-8") + b"\x00"
                f.write(b)
                h.update(b)
        good = h.hexdigest() == SHA[name]
        ok &= good
        print(name, len(idx), "documents", os.path.getsize(os.path.join(out, name)), "bytes", "sha256 matches" if good else "SHA256 DIFFERS")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
