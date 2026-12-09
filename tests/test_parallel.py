"""ParallelArray must read what bffile's LazyBioArray reads, and use each BioFile
on one thread at a time."""

from __future__ import annotations

import logging
import threading
import time
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pytest
from bffile import BioFile

from napari_bioformats import _parallel, _plugin, _series_selector
from napari_bioformats._parallel import ParallelArray, ReaderPool

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

s_ = np.s_


@pytest.fixture
def fake_file(tmp_path: Path) -> Callable[..., str]:
    """An empty Bio-Formats `.fake` file, configured by its name, e.g. "sizeZ=3".

    Its planes differ, but its rows are all the same.
    """

    def make(*params: str) -> str:
        path = tmp_path / f"{'&'.join(('test', 'sizeX=64', 'sizeY=48', *params))}.fake"
        path.touch()
        return str(path)

    return make


@pytest.fixture
def pnm_file(tmp_path: Path) -> Callable[[bool], str]:
    """A PGM (or PPM, if rgb) image of random pixels, so rows differ too."""

    def make(rgb: bool) -> str:
        shape = (48, 64, 3) if rgb else (48, 64)
        data = np.random.default_rng(0).integers(0, 256, shape, dtype=np.uint8)
        path = tmp_path / ("random.ppm" if rgb else "random.pgm")
        path.write_bytes(b"P6" if rgb else b"P5")
        with path.open("ab") as f:
            f.write(b"\n64 48\n255\n" + data.tobytes())
        return str(path)

    return make


def _pool(path: str, size: int) -> ReaderPool:
    return ReaderPool(BioFile(path).open(), size)


def _serial(path: str) -> Any:
    return BioFile(path).open().as_array()


@pytest.mark.parametrize(
    "key",
    [
        (),
        0,
        (1, 2),
        s_[:, 1, 1:3],
        s_[..., 5:20, 3:40],
        s_[-1, ..., -1],
        s_[0, :, 0, 10],
    ],
)
@pytest.mark.parametrize("size", [1, 4])
def test_reads_match_lazybioarray(fake_file: Callable, key: Any, size: int) -> None:
    path = fake_file("sizeT=2", "sizeC=3", "sizeZ=4")
    arr, lazy = ParallelArray(_pool(path, size), 0), _serial(path)
    assert arr.shape == lazy.shape
    assert arr[key].shape == lazy[key].shape
    np.testing.assert_array_equal(np.asarray(arr[key]), np.asarray(lazy[key]))


def test_views_of_views(fake_file: Callable) -> None:
    path = fake_file("sizeT=2", "sizeC=3", "sizeZ=4")
    arr, lazy = ParallelArray(_pool(path, 4), 0), _serial(path)
    np.testing.assert_array_equal(
        np.asarray(arr[1][1:3][..., 0, 5:9]), np.asarray(lazy[1][1:3][..., 0, 5:9])
    )


def test_numpy_integer_index(fake_file: Callable) -> None:
    path = fake_file("sizeT=2", "sizeC=3")
    arr, lazy = ParallelArray(_pool(path, 2), 0), _serial(path)
    # LazyBioArray only takes Python ints
    np.testing.assert_array_equal(np.asarray(arr[np.int64(1)]), np.asarray(lazy[1]))


def test_empty_view(fake_file: Callable) -> None:
    arr = ParallelArray(_pool(fake_file("sizeT=2", "sizeC=3"), 2), 0)
    assert arr[1, 2:1].shape == np.asarray(arr[1, 2:1]).shape == (0, 1, 48, 64)


def test_unsupported_keys(fake_file: Callable) -> None:
    arr = ParallelArray(_pool(fake_file("sizeZ=4"), 2), 0)
    with pytest.raises(NotImplementedError):
        arr[..., ::2]
    with pytest.raises(IndexError):
        arr[0, 0, 4]
    with pytest.raises(IndexError):
        arr[0, 0, 0, 0, 0, 0]


@pytest.mark.parametrize("rgb", [False, True])
def test_plane_split_into_tiles(
    pnm_file: Callable, rgb: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = pnm_file(rgb)
    arr, lazy = ParallelArray(_pool(path, 4), 0), _serial(path)
    arr._tile_size = (16, 16)  # the PNM reader reads whole planes
    regions: list[tuple[slice, slice]] = []
    read_plane = BioFile.read_plane

    def recording_read_plane(self: BioFile, *args: Any, **kwargs: Any) -> np.ndarray:
        regions.append(args[3:5])
        return read_plane(self, *args, **kwargs)

    monkeypatch.setattr(BioFile, "read_plane", recording_read_plane)
    keys = [s_[0, 0, 0, 5:40, 7:60], s_[0, 0, 0, 20:21, 33]]
    if rgb:
        keys.append(s_[0, 0, 0, 5:40, 7:60, 1:])
    for key in keys:
        np.testing.assert_array_equal(np.asarray(arr[key]), np.asarray(lazy[key]))
    # rows 5:40 cross 2 tile edges and columns 7:60 cross 3: 3 x 4 tiles
    spans = [(y.start, y.stop, x.start, x.stop) for y, x in regions]
    assert sorted(spans[:12]) == [
        (*ys, *xs)
        for ys in [(5, 16), (16, 32), (32, 40)]
        for xs in [(7, 16), (16, 32), (32, 48), (48, 60)]
    ]
    assert spans[12] == (20, 21, 33, 34)


def test_extra_readers_skip_original_metadata(pnm_file: Callable) -> None:
    pool = _pool(pnm_file(False), 4)
    arr = ParallelArray(pool, 0)
    arr._tile_size = (16, 16)  # so that a plane is read by several readers
    np.asarray(arr)
    extra = [bf for bf in pool._idle if bf is not pool.biofile]
    assert extra
    assert pool.biofile.global_metadata()  # the PGM reader's one entry
    assert all(not bf.global_metadata() for bf in extra)


def test_planes_are_not_split_without_narrower_tiles(
    pnm_file: Callable, monkeypatch: pytest.MonkeyPatch
) -> None:
    arr = ParallelArray(_pool(pnm_file(False), 4), 0)
    arr._tile_size = (16, 64)  # strips as wide as the image
    calls: list[int] = []
    read_plane = BioFile.read_plane
    monkeypatch.setattr(
        BioFile, "read_plane", lambda *a, **kw: calls.append(1) or read_plane(*a, **kw)
    )
    np.asarray(arr)
    assert len(calls) == 1


def test_each_biofile_reads_on_one_thread_at_a_time(
    fake_file: Callable, monkeypatch: pytest.MonkeyPatch
) -> None:
    pool = _pool(fake_file("sizeT=2", "sizeC=3", "sizeZ=4"), 3)
    arr, lazy = ParallelArray(pool, 0), _serial(pool.biofile.filename)
    expected = np.asarray(lazy)
    lock = threading.Lock()
    busy: set[int] = set()
    used: set[int] = set()
    shared: list[int] = []
    read_plane = BioFile.read_plane

    def tracking_read_plane(self: BioFile, *args: Any, **kwargs: Any) -> np.ndarray:
        with lock:
            if id(self) in busy:
                shared.append(id(self))
            busy.add(id(self))
            used.add(id(self))
        try:
            time.sleep(0.001)
            return read_plane(self, *args, **kwargs)
        finally:
            with lock:
                busy.discard(id(self))

    monkeypatch.setattr(BioFile, "read_plane", tracking_read_plane)
    errors: list[BaseException] = []

    def read_some() -> None:
        try:
            for _ in range(5):
                np.testing.assert_array_equal(np.asarray(arr), expected)
        except BaseException as e:
            errors.append(e)

    threads = [threading.Thread(target=read_some) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    assert shared == []
    assert len(used) == pool._n_open == 3
    assert len(pool._idle) == 3


def test_reads_serially_without_heap_for_more(
    fake_file: Callable, monkeypatch: pytest.MonkeyPatch
) -> None:
    pool = _pool(fake_file("sizeZ=8"), 4)
    arr = ParallelArray(pool, 0)
    monkeypatch.setattr(_parallel, "_java_heap_budget", lambda: 0)
    np.asarray(arr)
    assert pool._n_open == 1


@pytest.mark.parametrize("failing", ["caller", "helper"])
def test_error_is_raised_and_readers_given_back(
    fake_file: Callable, monkeypatch: pytest.MonkeyPatch, failing: str
) -> None:
    pool = _pool(fake_file("sizeZ=8"), 4)
    arr = ParallelArray(pool, 0)
    read_plane = BioFile.read_plane
    helper_reading = threading.Event()

    def failing_read_plane(self: BioFile, *args: Any, **kwargs: Any) -> np.ndarray:
        if self is pool.biofile:  # the calling thread's reader
            assert helper_reading.wait(5)
            if failing == "caller":
                raise OSError("bad plane")
        else:
            helper_reading.set()
            if failing == "helper":
                raise OSError("bad plane")
            time.sleep(0.05)  # still reading when the caller fails
        return read_plane(self, *args, **kwargs)

    monkeypatch.setattr(BioFile, "read_plane", failing_read_plane)
    with pytest.raises(OSError, match="bad plane"):
        np.asarray(arr)
    assert len(pool._idle) == pool._n_open


def test_reads_when_no_more_readers_open(
    fake_file: Callable,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    path = fake_file("sizeZ=8")
    pool = _pool(path, 4)
    arr = ParallelArray(pool, 0)

    def failing_biofile(*args: Any, **kwargs: Any) -> BioFile:
        raise OSError("Too many open files")

    monkeypatch.setattr(_parallel, "BioFile", failing_biofile)
    with caplog.at_level(logging.WARNING):
        data = np.asarray(arr)
    np.testing.assert_array_equal(data, np.asarray(_serial(path)))
    assert pool.size == pool._n_open == 1
    assert "Too many open files" in caplog.text


def test_reader_function_layers_read_in_parallel(
    fake_file: Callable, monkeypatch: pytest.MonkeyPatch
) -> None:
    from napari.layers import Image
    from napari.layers.utils.stack_utils import split_channels

    monkeypatch.setattr(_series_selector, "get_series", lambda bf: [0])
    path = fake_file("sizeC=2", "sizeZ=3", "pixelType=uint16")
    (layer_data,) = _plugin._reader_function(path)
    data, kwargs, _ = cast("tuple[Any, dict, str]", layer_data)
    assert isinstance(data, ParallelArray)
    expected = np.asarray(_serial(path))
    channels = split_channels(cast("Any", data), kwargs["channel_axis"])
    for c, (channel, *_) in enumerate(channels):
        assert isinstance(channel, ParallelArray)  # napari slices it lazily
        layer = Image(channel)  # reads it for the contrast limits
        assert layer.contrast_limits == [expected[:, c].min(), expected[:, c].max()]
        np.testing.assert_array_equal(np.asarray(channel), expected[:, c])
