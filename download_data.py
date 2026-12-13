"""
Download the two public datasets into data/ (run this first).

    python download_data.py

* MNIST (4 files, ~11 MB) from the GitHub mirror https://github.com/fgnt/mnist
* PubLayNet example pages (20 images + annotations, ~6 MB) from
  https://github.com/ibm-aur-nlp/PubLayNet/tree/master/examples
"""
import os
import urllib.request

ROOT = os.path.dirname(os.path.abspath(__file__))

MNIST_URL = "https://raw.githubusercontent.com/fgnt/mnist/master/"
MNIST_FILES = ["train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz",
               "t10k-images-idx3-ubyte.gz", "t10k-labels-idx1-ubyte.gz"]

PUBLAYNET_URL = "https://raw.githubusercontent.com/ibm-aur-nlp/PubLayNet/master/"
PUBLAYNET_PAGES = [
    "PMC3576793_00004", "PMC3654277_00006", "PMC3777717_00006", "PMC3863500_00003",
    "PMC3976938_00002", "PMC4027932_00001", "PMC4527132_00004", "PMC4760359_00006",
    "PMC4954804_00001", "PMC4972521_00010", "PMC5302692_00002", "PMC5344221_00010",
    "PMC5432924_00001", "PMC5447509_00002", "PMC5491943_00004", "PMC5514520_00012",
    "PMC5590435_00004", "PMC5618295_00004", "PMC5624106_00000", "PMC5678782_00005",
]


def fetch(url, dest):
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        print("already there:", os.path.relpath(dest, ROOT))
        return
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    print("downloading", url)
    urllib.request.urlretrieve(url, dest)


def main():
    for f in MNIST_FILES:
        fetch(MNIST_URL + f, os.path.join(ROOT, "data", "mnist", f))
    pub = os.path.join(ROOT, "data", "publaynet_samples")
    for name in PUBLAYNET_PAGES:
        fetch(f"{PUBLAYNET_URL}examples/{name}.jpg", os.path.join(pub, f"{name}.jpg"))
    fetch(PUBLAYNET_URL + "examples/samples.json", os.path.join(pub, "samples.json"))
    fetch(PUBLAYNET_URL + "LICENSE.md", os.path.join(pub, "LICENSE_PubLayNet.md"))
    print("done - datasets are in data/")


if __name__ == "__main__":
    main()
