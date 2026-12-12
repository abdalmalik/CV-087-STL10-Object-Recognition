"""Data loading: column-major transpose, labels, folds, verification, extraction, download."""

from __future__ import annotations

import io
import pickle
import tarfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pytest

from stl10_bovw import data as D

from conftest import CLASS_NAMES, write_images


def asymmetric_image() -> np.ndarray:
    """An image whose rows, columns and channels are all distinguishable."""
    img = np.zeros((96, 96, 3), dtype=np.uint8)
    img[:20, :40, 0] = 255  # red block: top-left, wider than tall
    img[:, :, 1] = np.linspace(0, 250, 96, dtype=np.uint8)[None, :]  # green grows to the right
    img[:, :, 2] = np.linspace(0, 250, 96, dtype=np.uint8)[:, None]  # blue grows downwards
    return img


def test_column_major_roundtrip(tmp_path):
    """Bytes written by the column-major *definition* load back unchanged."""
    raw = tmp_path / "raw" / "stl10_binary"
    raw.mkdir(parents=True)
    imgs = np.stack([asymmetric_image(), asymmetric_image()[::-1]])  # second one flipped vertically
    write_images(raw / "train_X.bin", imgs)
    loaded = D.STL10Images(raw, "train").get([0, 1])
    assert loaded.shape == (2, 96, 96, 3) and loaded.dtype == np.uint8
    np.testing.assert_array_equal(loaded, imgs)
    # orientation sanity: red block top-left, green increases left->right, blue top->bottom
    assert loaded[0, 5, 30, 0] == 255 and loaded[0, 30, 5, 0] == 0
    assert loaded[0, 50, 90, 1] > loaded[0, 50, 5, 1]
    assert loaded[0, 90, 50, 2] > loaded[0, 5, 50, 2]


def test_raw_bytes_are_column_major():
    """The first 96 bytes of channel 0 are the first image *column*, not row."""
    img = asymmetric_image()
    raw = np.ascontiguousarray(img.transpose(2, 1, 0))[None]  # (1, channel, x, y)
    np.testing.assert_array_equal(D.raw_to_hwc(raw)[0], img)
    np.testing.assert_array_equal(raw[0, 0, 0, :], img[:, 0, 0])  # column x=0, all rows


def test_get_preserves_requested_order(synthetic_dataset):
    src = D.STL10Images(synthetic_dataset["raw"], "train")
    idx = [7, 2, 11, 2]
    np.testing.assert_array_equal(src.get(idx), synthetic_dataset["x_train"][idx])


def test_labels_are_zero_based(synthetic_dataset):
    y = D.load_labels(synthetic_dataset["raw"], "train")
    assert y.min() == 0 and y.max() == 9
    np.testing.assert_array_equal(y, synthetic_dataset["y_train"])


def test_class_names_and_folds(synthetic_dataset):
    raw = synthetic_dataset["raw"]
    assert D.load_class_names(raw) == CLASS_NAMES
    folds = D.load_folds(raw, n_train=200)
    assert len(folds) == 10
    for got, expected in zip(folds, synthetic_dataset["folds"]):
        np.testing.assert_array_equal(got, expected)


def test_folds_out_of_range_rejected(tmp_path):
    (tmp_path / "fold_indices.txt").write_text("\n".join(["0 1 2"] * 9 + ["0 1 999"]))
    with pytest.raises(D.DatasetError):
        D.load_folds(tmp_path, n_train=10)


def test_memmap_is_lazy_and_picklable(synthetic_dataset):
    src = D.STL10Images(synthetic_dataset["raw"], "unlabeled")
    assert src._mm is None  # nothing read yet
    src.get([0])
    assert isinstance(src._mm, np.memmap)
    clone = pickle.loads(pickle.dumps(src))  # what joblib does for worker processes
    assert clone._mm is None
    np.testing.assert_array_equal(clone.get([3]), src.get([3]))


def test_verify_dataset_consistency_and_truncation(synthetic_dataset, tmp_path):
    summary = D.verify_dataset(synthetic_dataset["raw"], official=False)
    assert summary["splits"]["train"]["n_images"] == 200
    assert summary["splits"]["test"]["class_counts"]["cat"] == 10
    with pytest.raises(D.DatasetError):  # synthetic sizes are not the official ones
        D.verify_dataset(synthetic_dataset["raw"], official=True)
    # a truncated image file must be detected
    raw = tmp_path / "raw" / "stl10_binary"
    raw.mkdir(parents=True)
    for name in D.EXPECTED_FILES:
        (raw / name).write_bytes((synthetic_dataset["raw"] / name).read_bytes())
    (raw / "train_X.bin").write_bytes((raw / "train_X.bin").read_bytes()[:-100])
    with pytest.raises(D.DatasetError):
        D.verify_dataset(raw, official=False)


def test_ensure_dataset_helpful_error(tmp_path):
    with pytest.raises(D.DatasetError, match="download_data.py"):
        D.ensure_dataset(tmp_path)


def test_stratified_subset_is_balanced(synthetic_dataset):
    y = synthetic_dataset["y_train"]
    idx = D.stratified_subset(y, per_class=5, seed=1)
    assert len(idx) == 50 and np.all(np.bincount(y[idx]) == 5)
    np.testing.assert_array_equal(idx, D.stratified_subset(y, per_class=5, seed=1))  # deterministic


def test_safe_extract_whitelist(tmp_path):
    archive = tmp_path / "stl10_binary.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        for name in D.EXPECTED_FILES:
            payload = f"content of {name}".encode()
            info = tarfile.TarInfo(f"stl10_binary/{name}")
            info.size = len(payload)
            tar.addfile(info, io.BytesIO(payload))
        evil = tarfile.TarInfo("../evil.txt")
        evil.size = 4
        tar.addfile(evil, io.BytesIO(b"evil"))
    out = D.safe_extract(archive, tmp_path / "data")
    assert sorted(p.name for p in out.iterdir()) == sorted(D.EXPECTED_FILES)
    assert not (tmp_path / "evil.txt").exists() and not (tmp_path / "data" / "evil.txt").exists()


class _RangeHandler(BaseHTTPRequestHandler):
    payload = bytes(range(256)) * 400  # 102,400 bytes

    def do_GET(self):  # noqa: N802 - http.server API
        data = self.payload
        rng = self.headers.get("Range")
        if rng:
            start = int(rng.split("=")[1].split("-")[0])
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{len(data) - 1}/{len(data)}")
            data = data[start:]
        else:
            self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):  # keep test output quiet
        pass


def test_download_resumes_from_partial_file(tmp_path):
    server = ThreadingHTTPServer(("127.0.0.1", 0), _RangeHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{server.server_address[1]}/file.bin"
        dest = tmp_path / "file.bin"
        full = _RangeHandler.payload
        (tmp_path / "file.bin.part").write_bytes(full[:30_000])  # simulate an interrupted download
        D.download_file(url, dest, expected_bytes=len(full))
        assert dest.read_bytes() == full
        assert not (tmp_path / "file.bin.part").exists()
        assert D.file_md5(dest) == __import__("hashlib").md5(full).hexdigest()
    finally:
        server.shutdown()
