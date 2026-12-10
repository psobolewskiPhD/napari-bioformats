"""Read one file with several Bio-Formats readers at once.

A `BioFile` has one Bio-Formats reader, which reads one plane or tile at a time.
Several `BioFile`s of the same file each have their own reader and file handle,
and JPype releases the GIL while Java decodes, so `ParallelArray` splits each
read into jobs (planes, or tiles of a plane) that run on a `ReaderPool`'s
`BioFile`s at once.
"""

from __future__ import annotations

import logging
import math
import operator
import os
import queue
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, suppress
from itertools import pairwise, product
from typing import TYPE_CHECKING, Any, TypeVar

import numpy as np
from bffile import BioFile
from jpype import JClass

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence

    # (index in the output, (t, c, z)), rows (start, stop), columns (start, stop)
    _Job = tuple[tuple[int, tuple[int, int, int]], tuple[int, int], tuple[int, int]]

T = TypeVar("T")

log = logging.getLogger(__name__)

# One set of threads for the whole process: JPype attaches every thread that
# calls Java to the JVM and never detaches it, so threads that come and go
# (e.g. an executor per file) would leak JVM threads.
_N_THREADS = min(32, (os.cpu_count() or 1) + 4)  # ThreadPoolExecutor's default
_EXECUTOR = ThreadPoolExecutor(_N_THREADS, thread_name_prefix="napari-bioformats-read")
_IDLE_THREADS = threading.Semaphore(_N_THREADS)

# Bio-Formats logs to bffile's logger, on the thread that called it
_quiet = threading.local()
logging.getLogger("bffile").addFilter(
    lambda r: r.levelno >= logging.ERROR or not getattr(_quiet, "active", False)
)


def _start_if_idle(fn: Callable[[], None]) -> bool:
    """Run `fn` on an idle pool thread, if there is one.

    Never queues `fn`: one waiting behind other reads would keep its read's
    output array alive, and start too late to help.
    """
    if not _IDLE_THREADS.acquire(blocking=False):
        return False

    def run() -> None:
        try:
            fn()
        finally:
            _IDLE_THREADS.release()

    _EXECUTOR.submit(run)
    return True


@contextmanager
def _without_java_log() -> Iterator[None]:
    """Drop Bio-Formats' log events below ERROR on this thread."""
    _quiet.active = True
    try:
        yield
    finally:
        _quiet.active = False


def default_size() -> int:
    """Readers per file: $NAPARI_BIOFORMATS_READERS, or one per CPU up to 8."""
    if env := os.environ.get("NAPARI_BIOFORMATS_READERS"):
        try:
            return max(1, int(env))
        except ValueError:
            log.warning("Ignoring NAPARI_BIOFORMATS_READERS=%r: not an integer", env)
    return min(8, os.cpu_count() or 1)


class ReaderPool:
    """`biofile` plus up to `size - 1` more `BioFile`s of the same file.

    Each read borrows a `BioFile` that no other thread is using, so once the
    pool has `biofile`, read it only through the pool. The extra `BioFile`s are
    opened when first needed, with only the metadata that reads need, and
    closed by their finalizers once the pool is freed.
    """

    def __init__(self, biofile: BioFile, size: int) -> None:
        self.biofile = biofile  # for metadata, which is safe from any thread
        self._size = size
        self._n_open = 1
        self._idle = [biofile]
        self._cond = threading.Condition()

    def __reduce__(self) -> tuple:
        # a copy (e.g. napari's Duplicate Layer) opens readers of its own
        return ReaderPool, (self.biofile, self._size)

    @property
    def size(self) -> int:
        return self._size

    @contextmanager
    def reader(self) -> Iterator[BioFile]:
        """Borrow a `BioFile`, waiting for one if all `size` are in use."""
        bf = self._take(wait=True)
        assert bf is not None
        try:
            yield bf
        finally:
            self._give_back(bf)

    def run(self, fn: Callable[[BioFile, T], None], jobs: Sequence[T], n: int) -> None:
        """Call `fn(bf, job)` for every job, on up to `n` `BioFile`s at once.

        The calling thread works through the jobs, and up to `n - 1` idle pool
        threads help, each with a `BioFile` of its own. A helper that finds none
        idle opens one, or, if it can't, leaves its share to the others. Returns
        once every job is done, without waiting for a helper that is still
        opening its `BioFile`. After an error, the others stop after their
        current job, and the first error is raised.
        """
        todo: queue.Queue[T] = queue.Queue()
        for job in jobs:
            todo.put(job)
        errors: list[BaseException] = []

        def drain(bf: BioFile) -> None:
            while True:
                try:
                    job = todo.get_nowait()
                except queue.Empty:
                    return
                try:
                    fn(bf, job)
                except BaseException as e:
                    errors.append(e)
                    with suppress(queue.Empty):  # drop the jobs left
                        while True:
                            todo.get_nowait()
                            todo.task_done()
                finally:
                    todo.task_done()

        def helper() -> None:
            if todo.empty():  # e.g. it started after the others read every job
                return
            bf = self._take(wait=False)
            if bf is not None:
                try:
                    drain(bf)
                finally:
                    self._give_back(bf)

        with self.reader() as bf:
            for _ in range(min(n, len(jobs)) - 1):
                if not _start_if_idle(helper):
                    break  # every thread is helping other reads
            drain(bf)
        todo.join()  # the helpers' jobs, not a helper still opening a `BioFile`
        if errors:
            raise errors[0]

    def _take(self, wait: bool) -> BioFile | None:
        """An idle `BioFile`, or a new one if fewer than `size` are open.

        Otherwise waits for one to be given back, or returns None if not `wait`.
        """
        with self._cond:
            while not self._idle and self._n_open >= self._size:
                if not wait:
                    return None
                self._cond.wait()
            if self._idle:
                return self._idle.pop()
            self._n_open += 1
        try:
            # Only the metadata that reads need: Bio-Formats skips the file's
            # original metadata, which bffile converts to Python on every open
            # (thousands of entries in some LIFs: slow, and slower still when
            # several readers open at once). Not for `self.biofile`: some
            # readers (e.g. SVS) then also leave out OME metadata (pixel size).
            with _without_java_log():  # it would repeat what `self.biofile` logged
                return BioFile(
                    self.biofile.filename,
                    meta=False,
                    # typed dict[str, bool], but bffile passes on str(value)
                    options={"metadata.level": "MINIMUM"},  # pyright: ignore[reportArgumentType]
                ).open()
        except Exception as e:  # e.g. too many open files
            log.warning("Could not open another reader of %s: %s", self.biofile, e)
            with self._cond:
                self._n_open -= 1
                self._size = self._n_open  # make do with the ones already open
            return self._take(wait)

    def _give_back(self, bf: BioFile) -> None:
        with self._cond:
            self._idle.append(bf)
            self._cond.notify()


class ParallelArray:
    """One resolution level of a series, read with a `ReaderPool`.

    Shaped like bffile's `LazyBioArray`: (T, C, Z, Y, X), plus samples (S) for
    RGB images. Indexing with integers and slices returns a view without
    reading; `np.asarray()` reads it. A read of at least as many planes as the
    pool has readers is split into one job per plane; otherwise each plane is
    split along the reader's tiles, if they are narrower than the image.
    """

    def __init__(self, pool: ReaderPool, series: int, resolution: int = 0) -> None:
        self._pool = pool
        self._series = series
        self._resolution = resolution
        meta = pool.biofile.core_metadata(series, resolution)
        self._dtype = meta.dtype
        self._width = meta.shape.x
        self._rgb = meta.shape.rgb
        # the indices this view reads per dimension (T, C, Z, Y, X and, for RGB,
        # S): a range, or an int for a dimension dropped by integer indexing
        self._region: tuple[range | int, ...] = tuple(
            range(n) for n in meta.shape.as_array_shape
        )
        # the reader's series and resolution must not change during a read
        with pool.reader() as bf:
            # TODO: public bffile API
            self._tile_size = bf._auto_tile_size(series, resolution)

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(len(r) for r in self._region if isinstance(r, range))

    @property
    def dtype(self) -> np.dtype:
        return self._dtype

    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    def size(self) -> int:
        return math.prod(self.shape)

    @property
    def nbytes(self) -> int:
        return self.size * self._dtype.itemsize

    def __repr__(self) -> str:
        return f"ParallelArray(shape={self.shape}, dtype={self.dtype})"

    def __getitem__(self, key: Any) -> ParallelArray:
        """A view of integers and slices (step 1) of this one.

        Like `LazyBioArray`, raises NotImplementedError for other indices.
        """
        region = list(self._region)
        kept = [(i, r) for i, r in enumerate(region) if isinstance(r, range)]
        for (i, r), k in zip(kept, _expand_key(key, len(kept)), strict=True):
            if isinstance(k, slice):
                if k.step not in (None, 1):
                    raise NotImplementedError("slices with a step are not supported")
                region[i] = r[k]
            else:
                try:
                    k = operator.index(k)
                except TypeError:
                    msg = f"indexing with {type(k).__name__} is not supported"
                    raise NotImplementedError(msg) from None
                region[i] = r[k]
        view = object.__new__(ParallelArray)
        view.__dict__.update(self.__dict__, _region=tuple(region))
        return view

    def __array__(self, dtype: Any = None, copy: bool | None = None) -> np.ndarray:
        t, c, z, y, x, *s = (
            r if isinstance(r, range) else range(r, r + 1) for r in self._region
        )
        planes = list(product(t, c, z))
        out = np.empty((len(planes), len(y), len(x), *map(len, s)), self._dtype)
        if out.size:
            self._read(out, planes, y, x, s[0] if s else None)
        out = out.reshape(self.shape)
        return out if dtype is None else out.astype(dtype, copy=False)

    def _read(
        self,
        out: np.ndarray,
        planes: list[tuple[int, int, int]],
        y: range,
        x: range,
        s: range | None,
    ) -> None:
        """Read `planes` (Y and X ranges, and S of RGB images) into `out`."""
        if len(planes) >= self._pool.size or self._tile_size[1] >= self._width:
            ys, xs = [(y.start, y.stop)], [(x.start, x.stop)]
        else:
            ys = _spans(y.start, y.stop, self._tile_size[0])
            xs = _spans(x.start, x.stop, self._tile_size[1])

        def read(bf: BioFile, job: _Job) -> None:
            (i, (t, c, z)), (ya, yb), (xa, xb) = job
            plane = bf.read_plane(
                t,
                c,
                z,
                slice(ya, yb),
                slice(xa, xb),
                series=self._series,
                resolution=self._resolution,
            )
            if s is not None:
                plane = plane[..., s.start : s.stop]
            out[i, ya - y.start : yb - y.start, xa - x.start : xb - x.start] = plane

        # like a serial read, which needs its largest job's bytes on the Java heap
        job_bytes = (
            max(b - a for a, b in ys)
            * max(b - a for a, b in xs)
            * self._rgb
            * self._dtype.itemsize
        )
        n = min(self._pool.size, max(1, _java_heap_budget() // job_bytes))
        self._pool.run(read, list(product(enumerate(planes), ys, xs)), n)


def _expand_key(key: Any, ndim: int) -> tuple:
    """`key` with one index per dimension: `...` and missing ones are `:`."""
    key = key if isinstance(key, tuple) else (key,)
    for i, k in enumerate(key):
        if k is Ellipsis:
            key = (*key[:i], *(slice(None),) * (ndim - len(key) + 1), *key[i + 1 :])
            break
    if len(key) > ndim:
        raise IndexError(f"too many indices for a {ndim}-dimensional array")
    return (*key, *(slice(None),) * (ndim - len(key)))


def _spans(start: int, stop: int, step: int) -> list[tuple[int, int]]:
    """[start, stop) split at multiples of `step`."""
    return list(pairwise([start, *range((start // step + 1) * step, stop, step), stop]))


def _java_heap_budget() -> int:
    """80% of the Java heap that is free or can still be allocated."""
    rt = JClass("java.lang.Runtime").getRuntime()
    return int(0.8 * (rt.maxMemory() - rt.totalMemory() + rt.freeMemory()))
