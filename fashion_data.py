"""Read and validate the four Fashion-MNIST IDX files."""

import gzip
import hashlib
from pathlib import Path
import struct
from urllib.error import URLError
from urllib.request import urlopen

import numpy as np


CLASSES = ("T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
           "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot")
FILES = {
    "train-images-idx3-ubyte.gz": "8d4fb7e6c68d591d4c3dfef9ec88bf0d",
    "train-labels-idx1-ubyte.gz": "25c81989df183df01b3e8a0aad5dffbe",
    "t10k-images-idx3-ubyte.gz": "bef4ecab320f06d8554ea6380940ec79",
    "t10k-labels-idx1-ubyte.gz": "bb300cfdad3c16e7a12a480ee83cd310",
}
MIRRORS = (
    "https://storage.googleapis.com/tensorflow/tf-keras-datasets/",
    "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/",
)


def checked_file(directory, name):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    expected = FILES[name]
    if path.is_file() and hashlib.md5(path.read_bytes()).hexdigest() == expected:
        return path

    errors = []
    for mirror in MIRRORS:
        try:
            with urlopen(mirror + name, timeout=60) as response:
                content = response.read()
            if hashlib.md5(content).hexdigest() != expected:
                raise ValueError("checksum mismatch")
            temporary = path.with_suffix(".part")
            temporary.write_bytes(content)
            temporary.replace(path)
            return path
        except (OSError, URLError, ValueError) as error:
            errors.append(str(error))
    raise RuntimeError(f"Unable to download {name}: {'; '.join(errors)}")


def load_portion(directory, prefix):
    image_path = checked_file(directory, f"{prefix}-images-idx3-ubyte.gz")
    label_path = checked_file(directory, f"{prefix}-labels-idx1-ubyte.gz")
    with gzip.open(image_path, "rb") as file:
        magic, image_count, height, width = struct.unpack(">IIII", file.read(16))
        if (magic, height, width) != (2051, 28, 28):
            raise ValueError(f"Unexpected image header in {image_path}")
        images = np.frombuffer(file.read(), dtype=np.uint8).copy()
    with gzip.open(label_path, "rb") as file:
        magic, label_count = struct.unpack(">II", file.read(8))
        labels = np.frombuffer(file.read(), dtype=np.uint8).astype(np.int64)
        if magic != 2049 or label_count != image_count or len(labels) != label_count:
            raise ValueError(f"Unexpected label header or length in {label_path}")
    return images.reshape(image_count, height, width), labels


def split_training(labels, seed=31415):
    """Use 2,000 train and 500 validation images per class, without overlap."""
    rng = np.random.default_rng(seed)
    train, validation = [], []
    for class_id in range(len(CLASSES)):
        order = rng.permutation(np.flatnonzero(labels == class_id))
        train.append(order[:2000])
        validation.append(order[2000:2500])
    return rng.permutation(np.concatenate(train)), rng.permutation(np.concatenate(validation))
