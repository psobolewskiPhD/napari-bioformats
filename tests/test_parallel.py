"""ParallelArray must read what bffile's LazyBioArray reads; ReaderPool must lend
each BioFile to one thread at a time."""

from __future__ import annotations

import copy
import logging
import pickle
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


def _wait_for_readers(pool: ReaderPool) -> None:
    """Wait until every open reader is back: helpers may still be giving theirs
    back, or opening one, after a read returns."""
    with pool._cond:
        assert pool._cond.wait_for(lambda: len(pool._idle) == pool._n_open, 5)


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
    assert arr[key].nbytes == lazy[key].nbytes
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
    with pytest.raises(NotImplementedError):
        arr[[0, 1]]
    with pytest.raises(NotImplementedError):
        arr[0, 0, np.array([0, 1])]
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


def _take_extra(pool: ReaderPool) -> BioFile:
    """Open another reader of `pool`'s file."""
    assert pool._take(wait=False) is pool.biofile
    extra = pool._take(wait=False)
    assert extra is not None
    return extra


def test_extra_readers_skip_original_metadata(pnm_file: Callable) -> None:
    pool = _pool(pnm_file(False), 2)
    assert pool.biofile.global_metadata()  # the PGM reader's one entry
    assert not _take_extra(pool).global_metadata()


def test_extra_readers_open_without_java_log(
    fake_file: Callable,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    pool = _pool(fake_file(), 2)
    open_ = BioFile.open

    def logging_open(self: BioFile) -> BioFile:
        # Bio-Formats logs to bffile's logger, on the thread that opens the file
        logging.getLogger("bffile").warning("Unknown Immersion value")
        logging.getLogger("bffile").error("Bad tile")
        return open_(self)

    monkeypatch.setattr(BioFile, "open", logging_open)
    with caplog.at_level(logging.WARNING):
        _take_extra(pool)
        assert "Unknown Immersion value" not in caplog.text
        assert "Bad tile" in caplog.text  # errors are kept
        BioFile(pool.biofile.filename).open()  # other opens still log
        assert "Unknown Immersion value" in caplog.text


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
    _wait_for_readers(pool)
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
    in_flight: list[int] = []  # helpers' jobs being read

    def failing_read_plane(self: BioFile, *args: Any, **kwargs: Any) -> np.ndarray:
        if self is pool.biofile:  # the calling thread's reader
            assert helper_reading.wait(5)
            if failing == "caller":
                raise OSError("bad plane")
        else:
            helper_reading.set()
            if failing == "helper":
                raise OSError("bad plane")
            in_flight.append(1)
            try:
                time.sleep(0.05)  # still reading when the caller fails
                return read_plane(self, *args, **kwargs)
            finally:
                in_flight.pop()
        return read_plane(self, *args, **kwargs)

    monkeypatch.setattr(BioFile, "read_plane", failing_read_plane)
    with pytest.raises(OSError, match="bad plane"):
        np.asarray(arr)
    assert not in_flight  # raised once the jobs that had started were done
    _wait_for_readers(pool)


def test_reads_when_no_more_readers_open(
    fake_file: Callable,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    path = fake_file("sizeZ=8")
    pool = _pool(path, 4)

    def failing_biofile(*args: Any, **kwargs: Any) -> BioFile:
        raise OSError("Too many open files")

    monkeypatch.setattr(_parallel, "BioFile", failing_biofile)
    with caplog.at_level(logging.WARNING), pool.reader():
        assert pool._take(wait=False) is None
    assert pool.size == pool._n_open == 1
    assert "Too many open files" in caplog.text
    data = np.asarray(ParallelArray(pool, 0))
    np.testing.assert_array_equal(data, np.asarray(_serial(path)))


def test_reads_do_not_wait_for_readers_to_open(
    fake_file: Callable, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = fake_file("sizeZ=8")
    pool = _pool(path, 4)
    arr = ParallelArray(pool, 0)
    opening: set[int] = set()  # threads opening a reader
    started, read_done = threading.Event(), threading.Event()
    biofile, read_plane = _parallel.BioFile, BioFile.read_plane

    def slow_biofile(*args: Any, **kwargs: Any) -> BioFile:
        opening.add(threading.get_ident())
        started.set()
        try:
            assert read_done.wait(5)
            return biofile(*args, **kwargs)
        finally:
            opening.discard(threading.get_ident())

    def read_plane_while_opening(self: BioFile, *args: Any, **kwargs: Any) -> Any:
        assert started.wait(5)  # a helper has started to open a reader
        return read_plane(self, *args, **kwargs)

    monkeypatch.setattr(_parallel, "BioFile", slow_biofile)
    monkeypatch.setattr(BioFile, "read_plane", read_plane_while_opening)
    np.testing.assert_array_equal(np.asarray(arr), np.asarray(_serial(path)))
    assert opening  # the read is done while a helper is still opening a reader
    read_done.set()
    _wait_for_readers(pool)
    assert pool._n_open > 1  # kept for the next read


def test_helpers_start_only_on_idle_threads(
    fake_file: Callable, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = fake_file("sizeZ=8")
    arr, expected = ParallelArray(_pool(path, 4), 0), np.asarray(_serial(path))
    idle = threading.Semaphore(0)  # every thread is helping other reads
    monkeypatch.setattr(_parallel, "_IDLE_THREADS", idle)
    with monkeypatch.context() as m:
        m.setattr(_parallel, "_EXECUTOR", None)  # nothing may wait in its queue
        np.testing.assert_array_equal(np.asarray(arr), expected)
    idle.release()
    np.testing.assert_array_equal(np.asarray(arr), expected)
    assert idle.acquire(timeout=5)  # the helper's thread is idle again


def test_copies_open_readers_of_their_own(fake_file: Callable) -> None:
    arr = ParallelArray(_pool(fake_file("sizeT=2", "sizeZ=3"), 2), 0)[1]
    # e.g. napari's Duplicate Layer deep-copies the layer data
    for copied in (copy.deepcopy(arr), pickle.loads(pickle.dumps(arr))):
        assert copied._pool.biofile is not arr._pool.biofile
        np.testing.assert_array_equal(np.asarray(copied), np.asarray(arr))


@pytest.mark.parametrize(("env", "size"), [("3", 3), ("0", 1), ("all", None)])
def test_default_size(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    env: str,
    size: int | None,
) -> None:
    monkeypatch.delenv("NAPARI_BIOFORMATS_READERS", raising=False)
    default = _parallel.default_size()
    monkeypatch.setenv("NAPARI_BIOFORMATS_READERS", env)
    with caplog.at_level(logging.WARNING):
        assert _parallel.default_size() == (size or default)
    assert ("Ignoring" in caplog.text) == (size is None)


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
