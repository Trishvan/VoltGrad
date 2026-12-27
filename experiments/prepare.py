"""Write the two datasets in the flat format that dbwstudy reads.

digits: scikit-learn's bundled 8x8 digits, stratified 80/20 split, seed 0.
fashion: Fashion-MNIST from its GitHub repository, official 60k/10k split.
"""
import gzip, sys
import numpy as np

def write(path, xtr, ytr, xte, yte, scale):
    with open(path, "wb") as f:
        np.array([len(xtr), len(xte), xtr.shape[1], 10, scale], "<i4").tofile(f)
        for a in (xtr, ytr, xte, yte):
            a.astype("u1").tofile(f)

def digits(path, holdout=False):
    from sklearn.datasets import load_digits
    from sklearn.model_selection import train_test_split
    x, y = load_digits(return_X_y=True)
    xtr, xte, ytr, yte = train_test_split(x, y, test_size=0.2, random_state=0, stratify=y)
    if holdout:  # inner split of the training part, used only to pick the learning rate
        xtr, xte, ytr, yte = train_test_split(xtr, ytr, test_size=0.2, random_state=1, stratify=ytr)
    write(path, xtr, ytr, xte, yte, 16)

def fashion(src, path, holdout=False):
    rd = lambda n, o: np.frombuffer(gzip.open(f"{src}/{n}").read(), "u1", offset=o)
    xtr = rd("train-images-idx3-ubyte.gz", 16).reshape(-1, 784)
    ytr = rd("train-labels-idx1-ubyte.gz", 8)
    xte = rd("t10k-images-idx3-ubyte.gz", 16).reshape(-1, 784)
    yte = rd("t10k-labels-idx1-ubyte.gz", 8)
    if holdout:  # last 10k training images, used only to pick the learning rate
        xtr, ytr, xte, yte = xtr[:50000], ytr[:50000], xtr[50000:], ytr[50000:]
    write(path, xtr, ytr, xte, yte, 255)

if __name__ == "__main__":
    src, out = sys.argv[1], sys.argv[2]
    digits(f"{out}/digits.bin")
    digits(f"{out}/digits_val.bin", holdout=True)
    fashion(src, f"{out}/fashion.bin")
    fashion(src, f"{out}/fashion_val.bin", holdout=True)
