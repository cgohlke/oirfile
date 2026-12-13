# test_oirfile.py

# Copyright (c) 2025-2026, Christoph Gohlke
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# * Redistributions of source code must retain the above copyright
#   notice, this list of conditions and the following disclaimer.
# * Redistributions in binary form must reproduce the above copyright
#   notice, this list of conditions and the following disclaimer in the
#   documentation and/or other materials provided with the distribution.
# * Neither the name of the copyright holders nor the names of any
#   contributors may be used to endorse or promote products derived
#   from this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
# ARE DISCLAIMED.  IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE
# LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
# CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
# SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
# INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
# CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
# ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
# POSSIBILITY OF SUCH DAMAGE.

"""Unittests for the oirfile package.

:Version: 2026.10.22

"""

import contextlib
import glob
import io
import os
import pathlib
import sys
import sysconfig

import numpy
import pytest
from xarray import DataArray

try:
    import fsspec
except ImportError:
    fsspec = None

import oirfile
from oirfile import (
    METADATA,
    MpoirFile,
    OirArea,
    OirFile,
    OirFileError,
    OirGroup,
    OirReference,
    OirScanner,
    PoirFile,
    __version__,
    imread,
)
from oirfile.oirfile import BinaryFile, FileCache

HERE = pathlib.Path(os.path.dirname(__file__))
DATA = HERE / 'data'


@pytest.mark.skipif(__doc__ is None, reason='__doc__ is None')
def test_version():
    """Assert oirfile versions match docstrings."""
    ver = ':Version: ' + __version__
    assert ver in __doc__
    assert ver in oirfile.__doc__


class TestBinaryFile:
    """Test BinaryFile with different file-like inputs."""

    def setup_method(self):
        self.filename = os.path.normpath(DATA / 'binary.bin')
        if not os.path.exists(self.filename):
            pytest.skip(f'{self.filename!r} not found')

    def validate(
        self,
        fh: BinaryFile,
        filepath: str | None = None,
        filename: str | None = None,
        dirname: str | None = None,
        name: str | None = None,
        *,
        closed: bool = True,
    ) -> None:
        """Assert BinaryFile attributes."""
        if filepath is None:
            filepath = self.filename
        if filename is None:
            filename = os.path.basename(self.filename)
        if dirname is None:
            dirname = os.path.dirname(self.filename)
        if name is None:
            name = fh.filename

        attrs = fh.attrs
        assert attrs['name'] == name
        assert attrs['filepath'] == filepath

        assert fh.filepath == filepath
        assert fh.filename == filename
        assert fh.dirname == dirname
        assert fh.name == name
        assert fh.closed is False
        assert fh.filesize == 256
        assert len(fh.filehandle.read()) == 256
        fh.filehandle.seek(10)
        assert fh.filehandle.tell() == 10
        assert fh.filehandle.read(1) == b'\n'
        fh.close()
        # underlying filehandle may still be be open if
        # BinaryFile was given an open filehandle
        assert fh._fh.closed is closed
        # BinaryFile always reports itself as closed after close() is called
        assert fh.closed

    def test_str(self):
        """Test BinaryFile with str path."""
        file = self.filename
        with BinaryFile(file) as fh:
            self.validate(fh, closed=True)

    def test_pathlib(self):
        """Test BinaryFile with pathlib.Path."""
        file = pathlib.Path(self.filename)
        with BinaryFile(file) as fh:
            self.validate(fh, closed=True)

    def test_open_file(self):
        """Test BinaryFile with open binary file."""
        with open(self.filename, 'rb') as fh, BinaryFile(fh) as bf:
            self.validate(bf, closed=False)

    def test_bytesio(self):
        """Test BinaryFile with BytesIO."""
        with open(self.filename, 'rb') as fh:
            file = io.BytesIO(fh.read())
        with BinaryFile(file) as fh:
            self.validate(
                fh,
                filepath='',
                filename='',
                dirname='',
                name='BytesIO',
                closed=False,
            )

    @pytest.mark.skipif(fsspec is None, reason='fsspec not installed')
    def test_fsspec_openfile(self):
        """Test BinaryFile with fsspec OpenFile."""
        file = fsspec.open(self.filename)
        with BinaryFile(file) as fh:
            self.validate(fh, closed=True)

    @pytest.mark.skipif(fsspec is None, reason='fsspec not installed')
    def test_fsspec_localfileopener(self):
        """Test BinaryFile with fsspec LocalFileOpener."""
        with fsspec.open(self.filename) as file, BinaryFile(file) as fh:
            self.validate(fh, closed=False)

    def test_text_file_fails(self):
        """Test BinaryFile with open text file fails."""
        with open(self.filename) as fh:  # noqa: SIM117
            with pytest.raises(TypeError):
                BinaryFile(fh)

    def test_file_extension_fails(self):
        """Test BinaryFile with wrong file extension fails."""
        ext = BinaryFile._ext
        BinaryFile._ext = {'.lif'}
        try:
            with pytest.raises(ValueError):
                BinaryFile(self.filename)
        finally:
            BinaryFile._ext = ext

    def test_file_not_seekable(self):
        """Test BinaryFile with non-seekable file fails."""

        class File:
            # mock file object without tell methods
            def seek(self):
                pass

        with pytest.raises(ValueError):
            BinaryFile(File())

    def test_openfile_not_seekable(self):
        """Test BinaryFile with non-seekable file fails."""

        class File:
            # mock fsspec OpenFile without seek/tell methods
            @staticmethod
            def open(*args, **kwargs):
                del args, kwargs
                return File()

        with pytest.raises(ValueError):
            BinaryFile(File())

    def test_invalid_object(self):
        """Test BinaryFile with invalid file object fails."""

        class File:
            # mock non-file object
            pass

        with pytest.raises(TypeError):
            BinaryFile(File())

    def test_invalid_mode(self):
        """Test BinaryFile with invalid mode fails."""
        with pytest.raises(ValueError):
            BinaryFile(self.filename, mode='ab')

    def test_memmap_disabled(self):
        """Test memmap=False (default) does not memory-map file."""
        with BinaryFile(self.filename) as fh:
            assert fh._mm is None
        with BinaryFile(self.filename, memmap=False) as fh:
            assert fh._mm is None

    def test_memmap_bytesio_ignored(self):
        """Test memmap=True is silently ignored for BytesIO."""
        with open(self.filename, 'rb') as f:
            data = f.read()
        with BinaryFile(io.BytesIO(data), memmap=True) as fh:
            assert fh._mm is None
            assert bytes(fh._read_at(0, 4)) == b'\x00\x01\x02\x03'

    def test_memmap_mmap_object(self):
        """Test BinaryFile accepts an existing mmap.mmap as file handle."""
        import mmap as mmap_module

        with open(self.filename, 'rb') as f:
            mm = mmap_module.mmap(
                f.fileno(), 0, access=mmap_module.ACCESS_READ
            )
        arr = None
        try:
            with BinaryFile(mm, memmap=True) as fh:
                assert fh._mm is mm
                assert fh._mv is not None
                assert fh.memmapped
                assert fh.filesize == 256
                assert bytes(fh._read_at(0, 4)) == b'\x00\x01\x02\x03'
                arr = fh._read_array(10, 3, numpy.uint8)
                assert numpy.array_equal(arr, [10, 11, 12])
        finally:
            del arr  # release mmap-backed array before closing mmap
            mm.close()

    @pytest.mark.parametrize('memmap', [False, True])
    def test_read_at(self, memmap):
        """Test _read_at returns bytes or memoryview at offset."""
        with BinaryFile(self.filename, memmap=memmap) as fh:
            data = fh._read_at(0, 4)
            assert isinstance(data, memoryview if memmap else bytes)
            assert bytes(data) == b'\x00\x01\x02\x03'
            data = fh._read_at(10, 3)
            assert bytes(data) == b'\x0a\x0b\x0c'

    @pytest.mark.parametrize('memmap', [False, True])
    def test_read_into(self, memmap):
        """Test _read_into reads bytes at offset into existing uint8 buffer."""
        with BinaryFile(self.filename, memmap=memmap) as fh:
            buf = numpy.empty(4, numpy.uint8)
            n = fh._read_into(0, buf)
            assert n == 4
            assert numpy.array_equal(buf, [0, 1, 2, 3])

            buf = numpy.empty(3, numpy.uint8)
            n = fh._read_into(10, buf)
            assert n == 3
            assert numpy.array_equal(buf, [10, 11, 12])

            # read past end of file returns only available bytes
            buf = numpy.empty(8, numpy.uint8)
            n = fh._read_into(252, buf)
            assert n == 4
            assert numpy.array_equal(buf[:4], [252, 253, 254, 255])

    @pytest.mark.parametrize('memmap', [False, True])
    def test_read_array(self, memmap):
        """Test _read_array returns array at offset; dtype, count=-1, copy."""
        dtype = numpy.dtype('uint8')
        with BinaryFile(self.filename, memmap=memmap) as fh:
            arr = fh._read_array(0, 4, dtype)
            assert arr.dtype == dtype
            assert numpy.array_equal(arr, [0, 1, 2, 3])
            arr = fh._read_array(10, 3, dtype)
            assert numpy.array_equal(arr, [10, 11, 12])
            if memmap:
                assert not arr.flags.writeable
                arr_copy = fh._read_array(0, 4, dtype, copy=True)
                assert arr_copy.flags.writeable
                arr_copy[0] = 99  # must not raise
            else:
                # multi-byte dtype: binary.bin bytes as uint16 LE pairs
                arr16 = fh._read_array(0, 4, numpy.dtype('<u2'))
                assert numpy.array_equal(
                    arr16, [0x0100, 0x0302, 0x0504, 0x0706]
                )
            # count=-1 reads to end of file
            arr_end = fh._read_array(252, -1, dtype)
            assert numpy.array_equal(arr_end, [252, 253, 254, 255])

    def test_read_array_writable_memmap(self, tmp_path):
        """Test  writable=False makes mmap RO; writable=True keeps it RW."""
        tmpfile = tmp_path / 'test.bin'
        with open(self.filename, 'rb') as src:
            tmpfile.write_bytes(src.read())
        dtype = numpy.dtype('uint8')
        with BinaryFile(tmpfile, mode='r+', memmap=True) as fh:
            arr_ro = fh._read_array(0, 4, dtype)
            assert not arr_ro.flags.writeable
            arr_rw = fh._read_array(0, 4, dtype, writable=True)
            assert arr_rw.flags.writeable

    def test_read_array_truncate(self, caplog):
        """Test truncate=False raises; True returns partial; None logs."""
        import logging

        with (
            BinaryFile(io.BytesIO(bytes(range(5)))) as fh,
            pytest.raises(ValueError, match='expected 10 items, got 5'),
        ):
            fh._read_array(0, 10, numpy.uint8, truncate=False)
        with BinaryFile(io.BytesIO(bytes(range(5)))) as fh:
            arr = fh._read_array(0, 10, numpy.uint8, truncate=True)
            assert len(arr) == 5
            assert numpy.array_equal(arr, [0, 1, 2, 3, 4])
        logger = BinaryFile.__module__.split('.')[0]
        with (
            BinaryFile(io.BytesIO(bytes(range(5)))) as fh,
            caplog.at_level(logging.ERROR, logger=logger),
        ):
            arr = fh._read_array(0, 10, numpy.uint8, truncate=None)
        assert len(arr) == 5
        assert 'expected 10 items, got 5' in caplog.text

    def test_read_array_mmap_alignment(self, tmp_path):
        """Test mmap path truncates partial element to full boundary."""
        # 7 bytes; requesting 4 uint16 (8 bytes); 3 complete elements fit
        tmpfile = tmp_path / 'align.bin'
        tmpfile.write_bytes(b'\x01\x00\x02\x00\x03\x00\xff')
        dtype = numpy.dtype('<u2')
        with BinaryFile(tmpfile, memmap=True) as fh:
            arr = fh._read_array(0, 4, dtype, truncate=True)
            assert len(arr) == 3
            assert numpy.array_equal(arr, [1, 2, 3])
            # truncate=False must raise even on mmap path
            with pytest.raises(ValueError, match='expected 4 items, got 3'):
                fh._read_array(0, 4, dtype, truncate=False)

    def test_read_array_invalid_offset(self):
        """Test _read_array raises ValueError for negative offset."""
        with BinaryFile(io.BytesIO(bytes(range(8)))) as fh:  # noqa: SIM117
            with pytest.raises(ValueError, match='offset'):
                fh._read_array(-1, 4, numpy.uint8)

    def test_read_array_invalid_count(self):
        """Test _read_array raises ValueError for count < -1."""
        with BinaryFile(io.BytesIO(bytes(range(8)))) as fh:  # noqa: SIM117
            with pytest.raises(ValueError, match='count'):
                fh._read_array(0, -2, numpy.uint8)

    def test_write_at(self):
        """Test _write_at writes bytes to file at given offset."""
        with open(self.filename, 'rb') as fh:
            data = fh.read()
        file = io.BytesIO(data)
        with BinaryFile(file, mode='r+') as fh:
            fh._write_at(5, b'\xaa\xbb\xcc')
            assert bytes(fh._read_at(4, 5)) == b'\x04\xaa\xbb\xcc\x08'
        # verify persistence after close
        assert file.getvalue()[5:8] == b'\xaa\xbb\xcc'

    def test_write_at_memmap(self, tmp_path):
        """Test _write_at writes via mmap; mode='r+' creates writable mmap."""
        tmpfile = tmp_path / 'test.bin'
        tmpfile.write_bytes(pathlib.Path(self.filename).read_bytes())
        with BinaryFile(tmpfile, mode='r+', memmap=True) as fh:
            assert fh._mm is not None
            assert fh.writable
            assert bytes(fh._read_at(0, 4)) == b'\x00\x01\x02\x03'
            fh._write_at(5, b'\xaa\xbb\xcc')
        with BinaryFile(tmpfile) as fh:
            assert bytes(fh._read_at(5, 3)) == b'\xaa\xbb\xcc'

    def test_memmapped(self):
        """Test memmapped property reflects memory-map state."""
        with BinaryFile(self.filename) as fh:
            assert not fh.memmapped
        with BinaryFile(self.filename, memmap=True) as fh:
            assert fh.memmapped

    def test_writable(self, tmp_path):
        """Test writable property reflects file open mode."""
        tmpfile = tmp_path / 'test.bin'
        tmpfile.write_bytes(b'\x00' * 4)
        with BinaryFile(tmpfile) as fh:
            assert not fh.writable
        with BinaryFile(tmpfile, mode='r+') as fh:
            assert fh.writable

    def test_name_setter(self):
        """Test name setter updates display name and attrs."""
        with BinaryFile(self.filename) as fh:
            fh.name = 'custom'
            assert fh.name == 'custom'
            assert fh.attrs['name'] == 'custom'

    def test_set_lock(self):
        """Test set_lock enables and disables RLock; no-op when mmap active."""
        import threading

        with BinaryFile(self.filename) as fh:
            assert isinstance(fh.lock, contextlib.nullcontext)
            fh.set_lock(True)
            assert isinstance(fh.lock, type(threading.RLock()))
            fh.set_lock(False)
            assert isinstance(fh.lock, contextlib.nullcontext)
        with BinaryFile(self.filename, memmap=True) as fh:
            lock_before = fh.lock
            fh.set_lock(True)
            assert fh.lock is lock_before

    def test_repr(self):
        """Test __repr__ includes class name and file name."""
        with BinaryFile(self.filename) as fh:
            r = repr(fh)
            assert r.startswith('<BinaryFile ')
            assert 'binary.bin' in r


class TestFileCache:
    """Test FileCache class."""

    def test_lru_eviction(self, tmp_path):
        """Test least-recently-used handles are evicted and closed."""
        file1 = tmp_path / 'one.bin'
        file2 = tmp_path / 'two.bin'
        file1.write_bytes(b'abcdef')
        file2.write_bytes(b'uvwxyz')

        cache = FileCache(size=1)
        try:
            assert bytes(cache.read(str(file1), 1, 2)) == b'bc'
            fh1 = cache._files[str(file1)]
            assert not fh1.closed
            assert list(cache._files) == [str(file1)]

            assert bytes(cache.read(str(file2), 2, 3)) == b'wxy'
            fh2 = cache._files[str(file2)]
            assert fh1.closed
            assert not fh2.closed
            assert list(cache._files) == [str(file2)]

            assert bytes(cache.read(str(file1), 0, 3)) == b'abc'
            assert cache._files[str(file1)] is not fh1
            assert fh2.closed
        finally:
            cache.close()


class TestOirFile:
    """Test OirFile with different file-like inputs."""

    def setup_method(self):
        self.fname = os.path.normpath(DATA / 'xy_12bit__plant.oir')
        if not os.path.exists(self.fname):
            pytest.skip(f'{self.fname!r} not found')

    def validate(
        self, oir: OirFile, name: str = 'xy_12bit__plant.oir'
    ) -> None:
        """Assert OirFile attributes."""
        assert not oir.filehandle.closed
        assert oir.name == name
        assert repr(oir).startswith('<OirFile ')
        assert oir.sizes == {'Y': 512, 'X': 512}
        assert oir.dtype == numpy.dtype('<u2')
        data = oir.asarray()
        assert data.shape == (512, 512)
        assert data.dtype == numpy.dtype('<u2')
        assert data.min() >= 0
        assert data.max() <= 4095

    def test_str(self):
        """Test OirFile with str path."""
        file = self.fname
        with OirFile(file) as oir:
            self.validate(oir)

    def test_pathlib(self):
        """Test OirFile with pathlib.Path."""
        file = pathlib.Path(self.fname)
        with OirFile(file) as oir:
            self.validate(oir)

    def test_open_file(self):
        """Test OirFile with open binary file."""
        with open(self.fname, 'rb') as fh, OirFile(fh) as oir:
            self.validate(oir)

    def test_bytesio(self):
        """Test OirFile with BytesIO."""
        with open(self.fname, 'rb') as fh:
            file = io.BytesIO(fh.read())
        with OirFile(file) as oir:
            self.validate(oir, name='BytesIO')

    @pytest.mark.skipif(fsspec is None, reason='fsspec not installed')
    def test_fsspec_openfile(self):
        """Test OirFile with fsspec OpenFile."""
        file = fsspec.open(self.fname)
        with OirFile(file) as oir:
            self.validate(oir)

    @pytest.mark.skipif(fsspec is None, reason='fsspec not installed')
    def test_fsspec_localfileopener(self):
        """Test OirFile with fsspec LocalFileOpener."""
        with fsspec.open(self.fname) as file, OirFile(file) as oir:
            self.validate(oir)


def test_not_oir():
    """Test open non-OIR file raises exceptions."""
    with pytest.raises(OirFileError):
        imread(DATA / 'empty.bin')
    with pytest.raises(TypeError):
        imread(ValueError)


@pytest.mark.parametrize('memmap', [False, True])
def test_oir(memmap):
    """Test all public interfaces of OirFile."""
    fname = (
        DATA
        / 'imagesc-105684'
        / '1202-interval_30sec_sequence_frame_z stack.oir'
    )

    with OirFile(fname, memmap=memmap) as oir:
        # BinaryFile base
        assert not oir.closed
        assert not oir.filehandle.closed
        assert oir.name == '1202-interval_30sec_sequence_frame_z stack.oir'
        assert oir.filename == '1202-interval_30sec_sequence_frame_z stack.oir'
        assert oir.filepath == os.path.normpath(fname)
        assert oir.dirname == os.path.normpath(fname.parent)

        # shape properties
        assert oir.sizes == {'T': 5, 'Z': 8, 'C': 2, 'Y': 512, 'X': 512}
        assert oir.shape == (5, 8, 2, 512, 512)
        assert oir.dims == ('T', 'Z', 'C', 'Y', 'X')
        assert oir.ndim == 5
        assert oir.dtype == numpy.dtype('<u2')
        assert oir.nbytes == 41943040
        assert oir.size == 20971520

        # producer
        assert oir.producer == 'FLUOVIEW'

        # line-scan kymograph
        assert not oir.is_linescan

        # datetime
        assert oir.datetime == '2024-12-02T09:52:10.944+08:00'

        # attrs
        attrs = oir.attrs
        assert attrs['bitspersample'] == 16
        assert attrs['colortype'] == 'GrayScale'
        assert attrs['datetime'] == '2024-12-02T09:52:10.944+08:00'
        assert attrs['channel_wavelengths']['CH2'] == (500.0, 540.0)
        assert attrs['channel_wavelengths']['CH3'] == (570.0, 620.0)
        assert attrs['channel_wavelengths']['CH1'] == (None, None)

        # channels (all 5 defined in metadata)
        channels = oir.channels
        assert len(channels) == 5
        names = [ch.name for ch in channels]
        assert names == ['CH1', 'DAPI', 'CH2', 'CH3', 'Cy5']
        ch2 = next(ch for ch in channels if ch.name == 'CH2')
        assert ch2.start_wavelength == 500.0
        assert ch2.end_wavelength == 540.0

        # xml_metadata
        xml = oir.xml_metadata
        for key in (
            METADATA.FILEINFO,
            METADATA.LSMIMAGE,
            METADATA.ANNOTATION,
            METADATA.OVERLAY,
            METADATA.LUT,
            METADATA.IMAGEDEFINITION,
            METADATA.EVENTLIST,
            METADATA.FRAMEPROPERTIES,
        ):
            assert key in xml
        assert METADATA.CAMERAIMAGE not in xml
        assert len(xml[METADATA.FRAMEPROPERTIES]) == 40  # T=5 * Z=8

        # coords
        coords = oir.coords
        assert list(coords.keys()) == ['T', 'Z', 'C', 'Y', 'X']
        assert len(coords['T']) == 5
        assert len(coords['Z']) == 8
        assert list(coords['C']) == ['CH2', 'CH3']
        assert len(coords['Y']) == 512
        assert len(coords['X']) == 512
        assert coords['T'][0] == pytest.approx(0.0, abs=1.0)
        assert coords['T'][-1] == pytest.approx(120.0, rel=0.01)
        assert coords['Z'][0] == pytest.approx(4876.4, rel=0.01)
        assert coords['Z'][-1] == pytest.approx(4903.91, rel=0.01)
        assert coords['Y'][-1] == pytest.approx(1270.31, rel=0.01)
        assert coords['X'][-1] == pytest.approx(1270.31, rel=0.01)

        # timestamps
        assert oir.timestamps is not None
        assert len(oir.timestamps) == 40  # T=5 * Z=8
        assert oir.timestamps[1] == pytest.approx(2.249024, abs=1.0)

        # scanner
        scanner = oir.scanner
        assert isinstance(scanner, OirScanner)
        assert scanner.type == 'Galvano'
        assert scanner.pixel_speed == pytest.approx(0.002)

        # asarray
        data = oir.asarray()
        assert data.shape == oir.shape
        assert data.dtype == oir.dtype
        assert data.sum(dtype=numpy.uint64) == 9336857875

        # asxarray
        xa = oir.asxarray()
        assert isinstance(xa, DataArray)
        assert xa.shape == oir.shape
        assert xa.dims == oir.dims
        assert list(xa.coords['C'].values) == ['CH2', 'CH3']
        assert xa.name.endswith('30sec_sequence_frame_z stack.oir')

        # bitspersample and colortype properties
        assert oir.bitspersample == 16
        assert oir.colortype == 'GrayScale'

        # coord_units
        coord_units = oir.coord_units
        assert coord_units == {
            'T': 'second',
            'Z': 'micrometer',
            'Y': 'micrometer',
            'X': 'micrometer',
        }

        # coord_offsets
        coord_offsets = oir.coord_offsets
        assert 'T' in coord_offsets
        assert coord_offsets['T'] == 0.0
        assert coord_offsets['Z'] == pytest.approx(4876.4, rel=0.01)
        assert coord_offsets['Y'] == 0.0
        assert coord_offsets['X'] == 0.0

        # coord_scales
        coord_scales = oir.coord_scales
        assert coord_scales['T'] == pytest.approx(30.0, rel=0.01)
        assert coord_scales['Z'] == pytest.approx(3.930, rel=0.001)
        assert coord_scales['Y'] == pytest.approx(2.486, rel=0.001)
        assert coord_scales['X'] == pytest.approx(2.486, rel=0.001)

        # thumbnail
        thumb = oir.thumbnail
        assert isinstance(thumb, bytes)
        assert len(thumb) > 0
        assert thumb[:2] == b'BM'  # BMP header

        # reference
        ref = oir.reference
        assert isinstance(ref, OirReference)
        assert ref is not None
        assert ref.sizes == {'C': 2, 'Y': 512, 'X': 512}
        assert ref.shape == (2, 512, 512)
        assert ref.dims == ('C', 'Y', 'X')
        assert ref.ndim == 3
        assert ref.size == 2 * 512 * 512
        assert ref.nbytes == ref.size * ref.dtype.itemsize
        assert ref.dtype == numpy.dtype('<u2')
        assert ref.line_roi is None
        ref_attrs = ref.attrs
        assert isinstance(ref_attrs, dict)
        assert 'line_roi' not in ref_attrs
        ref_coords = ref.coords
        assert 'C' in ref_coords
        assert 'Y' in ref_coords
        assert 'X' in ref_coords
        assert len(ref_coords['C']) == 2
        assert len(ref_coords['Y']) == 512
        assert len(ref_coords['X']) == 512
        ref_units = ref.coord_units
        assert ref_units == {'Y': 'micrometer', 'X': 'micrometer'}
        ref_offsets = ref.coord_offsets
        assert ref_offsets == {'Y': 0.0, 'X': 0.0}
        ref_scales = ref.coord_scales
        assert 'Y' in ref_scales
        assert 'X' in ref_scales
        ref_data = ref.asarray()
        assert ref_data.shape == ref.shape
        assert ref_data.dtype == ref.dtype
        ref_xa = ref.asxarray()
        assert isinstance(ref_xa, DataArray)
        assert ref_xa.shape == ref.shape
        assert ref_xa.dims == ref.dims
        assert ref_xa.name == 'reference'
        assert repr(ref) == '<OirReference (C: 2, Y: 512, X: 512) uint16>'
        assert str(ref).startswith(repr(ref))

        # repr / str
        r = repr(oir)
        assert r == (
            "<OirFile '1202-interval_30sec_sequence_frame_z stack.oir'"
            ' (T: 5, Z: 8, C: 2, Y: 512, X: 512) uint16>'
        )
        assert str(oir).startswith(r)
        assert oir.filepath in str(oir)

    assert oir.closed


@pytest.mark.parametrize('out', ['memmap', 'ndarray', 'file'])
def test_oir_asarray_out(out, tmp_path):
    """Test OirFile.asarray out parameter variants."""
    fname = (
        DATA
        / 'imagesc-105684'
        / '1202-interval_30sec_sequence_frame_z stack.oir'
    )

    with OirFile(fname) as oir:
        expected = oir.asarray(out=None)
        shape = oir.shape
        dtype = oir.dtype
        if out == 'ndarray':
            out_arg = numpy.zeros(shape, dtype)
        elif out == 'file':
            out_arg = str(tmp_path / 'out.bin')
        else:
            out_arg = out  # None or 'memmap'
        data = oir.asarray(out=out_arg)
        assert data.shape == shape
        assert data.dtype == dtype
        assert numpy.array_equal(data, expected)
        del data  # ensure memmap file can be deleted


def test_oir_line_roi():
    """Test OirReference with line_roi coordinates."""
    fname = DATA / 'arvink1' / 'Fiber_000.oir'

    with OirFile(fname) as oir:
        ref = oir.reference
        assert ref is not None
        assert ref.sizes == {'Y': 2048, 'X': 2048}
        assert ref.shape == (2048, 2048)
        assert ref.dims == ('Y', 'X')
        assert ref.ndim == 2
        assert ref.dtype == numpy.dtype('<u2')
        # line_roi
        roi = ref.line_roi
        assert roi is not None
        assert len(roi) == 4
        assert roi == (369.0, 920.0, 324.0, 977.0)
        # attrs includes line_roi
        assert ref.attrs['line_roi'] == roi
        # str includes line_roi
        assert 'line_roi' in str(ref)
        # asarray
        data = ref.asarray()
        assert data.shape == ref.shape
        assert data.dtype == ref.dtype


def test_oir_thumbnail_only():
    """Test OirFile with thumbnail but no reference image."""
    fname = DATA / 'Caged Glu-3 point.oir'

    with OirFile(fname) as oir:
        assert oir.reference is None
        thumb = oir.thumbnail
        assert isinstance(thumb, bytes)
        assert len(thumb) > 0
        assert thumb[:2] == b'BM'


def test_oir_no_thumbnail_no_reference():
    """Test OirFile with neither thumbnail nor reference image."""
    fname = DATA / 'zenodo-13680725' / 'Map_A01.oir'

    with OirFile(fname) as oir:
        assert oir.thumbnail is None
        assert oir.reference is None
        assert oir.bitspersample == 16
        assert oir.colortype == 'GrayScale'


def test_oir_multifile():
    """Test OirFile spanning main file and companion files."""
    fname = DATA / 'zenodo-13680725' / 'Stitch_A01_G001.oir'

    with OirFile(fname, memmap=True) as oir:
        used = oir.companion_files
        assert len(used) == 1
        assert used[0].endswith('Stitch_A01_G001_00001')
        assert oir.sizes == {'Z': 53, 'C': 2, 'Y': 2540, 'X': 3554}
        data = oir.asarray()
        assert data.shape == (53, 2, 2540, 3554)
        assert data.dtype == numpy.dtype('<u2')
        assert data.max() > 0

    with OirFile(fname, multifile=False) as oir:
        assert len(oir.companion_files) == 0
        assert oir.sizes == {'Z': 30, 'C': 2, 'Y': 2540, 'X': 3554}
        data = oir.asarray()
        assert data.shape == (30, 2, 2540, 3554)
        assert data.dtype == numpy.dtype('<u2')
        assert data.max() > 0

    with OirFile(str(fname)[:-4] + '_00001') as oir:
        assert len(oir.companion_files) == 0
        assert oir.sizes == {'Z': 23, 'C': 2, 'Y': 2540, 'X': 3554}
        data = oir.asarray()
        assert data.shape == (23, 2, 2540, 3554)
        assert data.dtype == numpy.dtype('<u2')
        assert data.max() > 0


def test_oir_camera_rgb_reference():
    """Test OirFile with RGB reference and colortype."""
    fname = DATA / '220117_1058_195_COLOR3D^XY_Camera.oir'

    with OirFile(fname) as oir:
        assert oir.colortype == 'RGB'
        assert oir.bitspersample == 8
        ref = oir.reference
        assert ref is not None
        assert ref.shape == (3, 1024, 976)
        assert ref.dtype == numpy.dtype('uint8')
        thumb = oir.thumbnail
        assert isinstance(thumb, bytes)
        assert thumb[:2] == b'BM'


def test_oir_empty_colortype():
    """Test OirFile with empty colortype string."""
    fname = DATA / 'Caged Glu-3 point.oir'

    with OirFile(fname) as oir:
        assert oir.colortype == ''


def test_oir_issues3_reference():
    """Test reference image from issues3 time-series file."""
    fname = DATA / 'issues3' / '20190416_b_0001.oir'

    with OirFile(fname) as oir:
        assert oir.sizes == {'T': 2, 'Y': 512, 'X': 512}
        assert oir.bitspersample == 12
        assert oir.colortype == 'GrayScale'
        # thumbnail
        thumb = oir.thumbnail
        assert isinstance(thumb, bytes)
        assert thumb[:2] == b'BM'
        # reference (single-channel, no line_roi)
        ref = oir.reference
        assert ref is not None
        assert ref.sizes == {'Y': 512, 'X': 512}
        assert ref.shape == (512, 512)
        assert ref.ndim == 2
        assert ref.dtype == numpy.dtype('<u2')
        assert ref.line_roi is None
        data = ref.asarray()
        assert data.shape == (512, 512)
        assert data.dtype == ref.dtype
        # coord_scales / coord_offsets
        assert oir.coord_offsets['T'] == pytest.approx(0.0)
        assert oir.coord_scales['T'] == pytest.approx(1.086534)
        assert oir.coord_units['T'] == 'second'

        timestamps = oir.timestamps
        assert timestamps is not None
        assert len(timestamps) == 2
        assert timestamps[1] == pytest.approx(1.086534)


def test_oir_issues3_line_scan():
    """Test line scan with line_roi from issues3."""
    fname = DATA / 'issues3' / '20251030_A106_0002.oir'

    with OirFile(fname) as oir:
        # line-scan kymograph
        assert oir.is_linescan

        assert oir.sizes == {'T': 30000, 'X': 24}
        assert oir.bitspersample == 12

        coords = oir.coords
        assert coords['T'][0] == pytest.approx(0.0)
        assert coords['T'][1] == pytest.approx(0.001142)
        assert oir.coord_units['T'] == 'second'
        assert coords['X'][0] == pytest.approx(0.0)
        assert coords['X'][1] == pytest.approx(0.273931)
        assert oir.coord_units['X'] == 'micrometer'

        # reference with line_roi
        ref = oir.reference
        assert ref is not None
        assert ref.sizes == {'Y': 512, 'X': 512}
        assert ref.shape == (512, 512)
        roi = ref.line_roi
        assert roi == (250.0, 236.0, 244.0, 214.0)
        assert ref.attrs['line_roi'] == roi
        data = ref.asarray()
        assert data.shape == ref.shape
        assert data.dtype == ref.dtype
        coords = ref.coords
        assert coords['X'][0] == pytest.approx(0.0)
        assert coords['X'][1] == pytest.approx(0.274, rel=0.01)
        assert ref.coord_units['X'] == 'micrometer'
        assert coords['Y'][0] == pytest.approx(0.0)
        assert coords['Y'][1] == pytest.approx(0.274, rel=0.01)
        assert ref.coord_units['Y'] == 'micrometer'

        timestamps = oir.timestamps
        assert timestamps is not None
        assert len(timestamps) == 59
        assert timestamps.sum() == 0.0

        scanner = oir.scanner
        assert scanner is not None
        assert scanner.type == 'Galvano'
        assert scanner.series_interval == pytest.approx(1.142)


@pytest.mark.parametrize(
    ('fname', 'roi'),
    [
        ('20251030_A106_0003.oir', (248.0, 248.0, 229.0, 239.0)),
        ('20251030_A106_0004.oir', (214.0, 194.0, 218.0, 175.0)),
    ],
)
def test_oir_issues3_line_roi(fname, roi):
    """Test line_roi values for issues3 line scan files."""
    path = DATA / 'issues3' / fname
    if not path.exists():
        pytest.skip(f'{path!r} not found')
    with OirFile(path) as oir:
        ref = oir.reference
        assert ref is not None
        assert ref.line_roi == roi
        assert ref.sizes == {'Y': 512, 'X': 512}
        assert 'line_roi' in str(ref)


def test_oir_camera_rgb():
    """Test OirFile with RGB (S) dim, uint8, CAMERAIMAGE-only metadata."""
    fname = DATA / 'Stitch_A01_G001^XY_Camera.oir'

    with OirFile(fname) as oir:
        assert oir.sizes == {'S': 3, 'Y': 1741, 'X': 1741}
        assert oir.shape == (3, 1741, 1741)
        assert oir.dims == ('S', 'Y', 'X')
        assert oir.dtype == numpy.dtype('uint8')
        assert oir.datetime is None
        assert len(oir.channels) == 0
        xml = oir.xml_metadata
        assert METADATA.CAMERAIMAGE in xml
        assert METADATA.LSMIMAGE not in xml
        coords = oir.coords
        assert len(coords['S']) == 3
        data = oir.asarray()
        assert data.shape == (3, 1741, 1741)
        assert data.dtype == numpy.dtype('uint8')
        assert repr(oir)


def test_oir_snapshot_color2d():
    """Test PoirFile snapshot COLOR2D: short UID format t<N>_<guid>_<blk>."""
    fname = (
        DATA / 'zenodo-22017632' / '06_snapshot' / 'snapshot_color_10x.poir'
    )
    if not fname.exists():
        pytest.skip('zenodo-22017632 data not available')

    with PoirFile(fname) as poir:
        assert len(poir) == 1
        oir = next(iter(poir.values()))
        assert oir.sizes == {'S': 3, 'Y': 1024, 'X': 1024}
        assert oir.shape == (3, 1024, 1024)
        assert oir.dtype == numpy.dtype('uint8')
        assert oir.colortype == 'RGB'
        assert oir.bitspersample == 8
        assert len(oir.channels) == 0
        xml = oir.xml_metadata
        assert METADATA.CAMERAIMAGE in xml
        assert METADATA.LSMIMAGE not in xml
        data = oir.asarray()
        assert data.shape == (3, 1024, 1024)
        assert int(numpy.sum(data, dtype=numpy.uint64)) == 458625561


def test_oir_lsm_camera():
    """Test OirFile with both LSMIMAGE and CAMERAIMAGE metadata."""
    fname = DATA / '220117_1058_195_LSM3D^3D_LSM.oir'

    with OirFile(fname) as oir:
        assert oir.sizes == {'C': 3, 'Y': 1024, 'X': 1024}
        assert oir.shape == (3, 1024, 1024)
        assert oir.dims == ('C', 'Y', 'X')
        assert oir.dtype == numpy.dtype('<u2')
        assert oir.datetime == '2022-01-17T10:57:48.196+01:00'
        xml = oir.xml_metadata
        assert METADATA.LSMIMAGE in xml
        assert METADATA.CAMERAIMAGE in xml
        coords = oir.coords
        assert len(coords['C']) == 3
        data = oir.asarray()
        assert data.shape == (3, 1024, 1024)
        assert data.dtype == numpy.dtype('<u2')


def test_oir_lambda():
    """Test OirFile with L (lambda/spectral) dimension."""
    fname = (
        DATA
        / 'zenodo-12773657'
        / 'DAPI_mCherry_22Lambda-420-630-w10nm-s10nm.oir'
    )

    with OirFile(fname) as oir:
        assert oir.sizes == {'L': 22, 'Y': 512, 'X': 512}
        assert oir.shape == (22, 512, 512)
        assert oir.dims == ('L', 'Y', 'X')
        assert oir.dtype == numpy.dtype('<u2')
        coords = oir.coords
        assert list(coords.keys()) == ['L', 'Y', 'X']
        assert len(coords['L']) == 22
        assert coords['L'][0] == pytest.approx(420.0)
        assert coords['L'][-1] == pytest.approx(630.0)
        assert oir.coord_units['L'] == 'nanometer'
        data = oir.asarray()
        assert data.shape == (22, 512, 512)


def test_oir_t_l_z():
    """Test OirFile with T, L, Z, Y, X dimensions (all non-S dims)."""
    fname = (
        DATA
        / 'zenodo-12773657'
        / 'DAPI-mCherry_3T_4Z_5Lambda-420-630-w10nm-s50nm.oir'
    )

    with OirFile(fname) as oir:
        assert oir.sizes == {'T': 3, 'L': 5, 'Z': 4, 'Y': 512, 'X': 512}
        assert oir.shape == (3, 5, 4, 512, 512)
        assert oir.dims == ('T', 'L', 'Z', 'Y', 'X')
        assert oir.dtype == numpy.dtype('<u2')
        coords = oir.coords
        assert list(coords.keys()) == ['T', 'L', 'Z', 'Y', 'X']
        assert len(coords['T']) == 3
        assert len(coords['L']) == 5
        assert len(coords['Z']) == 4
        assert coords['L'][0] == pytest.approx(420.0)
        assert coords['Z'][0] == pytest.approx(4573.63, rel=0.01)
        data = oir.asarray()
        assert data.shape == (3, 5, 4, 512, 512)


def test_oir_z_no_c():
    """Test OirFile with Z dimension but no C (single-channel Z-stack)."""
    fname = DATA / 'etienne' / 'coupe shg stack_0001.oir'

    with OirFile(fname) as oir:
        assert oir.sizes == {'Z': 35, 'Y': 512, 'X': 512}
        assert oir.shape == (35, 512, 512)
        assert oir.dims == ('Z', 'Y', 'X')
        assert oir.dtype == numpy.dtype('<u2')
        assert oir.datetime == '2015-10-28T14:50:46.349-04:00'
        coords = oir.coords
        assert list(coords.keys()) == ['Z', 'Y', 'X']
        assert len(coords['Z']) == 35
        assert coords['Z'][0] == pytest.approx(8456.0, rel=0.01)
        data = oir.asarray()
        assert data.shape == (35, 512, 512)


def test_oir_time_scale_with_offset():
    """Time spacing excludes the start time and spans a full Z stack."""
    oir = OirFile.__new__(OirFile)
    oir.sizes = {'T': 2, 'Z': 2, 'Y': 1, 'X': 1}
    oir._pixel_length_x = oir._pixel_length_y = 0.0
    oir._frame_positions = {
        'TIMELAPSE': [1500.0, 1510.0, 1750.0, 1760.0],
        'ZSTACK': [0.0, 1.0, 0.0, 1.0],
    }
    assert oir.coords['T'] == pytest.approx([1.5, 1.75])
    assert oir.coord_offsets['T'] == pytest.approx(1.5)
    assert oir.coord_scales['T'] == pytest.approx(0.25)


def test_oir_t_no_c():
    """Test OirFile with T dimension but no C, and no IMAGEDEFINITION."""
    fname = DATA / 'Caged Glu-3 point.oir'

    with OirFile(fname) as oir:
        assert oir.sizes == {'T': 50, 'Y': 512, 'X': 512}
        assert oir.shape == (50, 512, 512)
        assert oir.dims == ('T', 'Y', 'X')
        assert oir.dtype == numpy.dtype('<u2')
        assert oir.datetime == '2003-12-24T16:47:40.000'
        assert len(oir.channels) == 1
        assert oir.channels[0].name == 'CH1'
        xml = oir.xml_metadata
        assert METADATA.IMAGEDEFINITION not in xml
        data = oir.asarray()
        assert data.shape == (50, 512, 512)


def test_oir_line_scan():
    """Test OirFile with Y exceeding per-frame height (long line scan)."""
    fname = DATA / 'arvink1' / 'Fiber_000.oir'

    with OirFile(fname) as oir:
        assert oir.is_linescan
        assert oir.sizes == {'T': 20000, 'X': 74}
        assert oir.shape == (20000, 74)
        assert oir.dims == ('T', 'X')
        assert oir.dtype == numpy.dtype('<u2')
        coords = oir.coords
        assert list(coords.keys()) == ['T', 'X']
        assert len(coords['T']) == 20000
        assert coords['T'][0] == pytest.approx(0.0)
        assert coords['T'][1] == pytest.approx(0.0014, rel=0.01)
        assert len(coords['X']) == 74
        data = oir.asarray()
        assert data.shape == (20000, 74)
        assert data.dtype == numpy.dtype('<u2')
        assert data.any()


def test_oir_empty_dims():
    """Test OirFile with no spatial dimensions (scalar image)."""
    fname = DATA / 'zenodo-13680725' / 'Map_A01.oir'

    with OirFile(fname) as oir:
        assert oir.sizes == {}
        assert oir.shape == ()
        assert oir.dims == ()
        assert oir.dtype == numpy.dtype('<u2')
        assert oir.datetime == '2024-09-04T08:47:21.683+02:00'
        assert len(oir.coords) == 0
        xml = oir.xml_metadata
        assert METADATA.IMAGEDEFINITION not in xml
        channels = oir.channels
        assert len(channels) == 3
        assert channels[0].name == 'CH1'
        assert channels[0].start_wavelength == pytest.approx(430.0)
        assert channels[0].end_wavelength == pytest.approx(470.0)
        data = oir.asarray()
        assert data.shape == ()
        assert data.dtype == numpy.dtype('<u2')
        assert repr(oir) == "<OirFile 'Map_A01.oir' () uint16>"


def test_poir_stitch():
    """Test PoirFile stitch.poir: two OIR files, shapes, refs, dtypes."""
    fname = DATA / 'stitch.poir'

    with PoirFile(fname) as poir:
        assert len(poir) == 2
        assert poir.filepath == os.path.abspath(fname)
        assert poir.dirname == os.path.abspath(fname.parent)
        assert poir.filename == 'stitch.poir'
        assert poir.name == 'stitch.poir'
        names = list(poir)
        assert names[0] == 'Stitch_A01_G001^XY_Camera.oir'
        assert names[1] == 'Stitch_A01_G001_0001^3D_LSM.oir'

        # camera OIR: RGB uint8
        cam = poir[names[0]]
        assert cam.sizes == {'S': 3, 'Y': 1741, 'X': 1741}
        assert cam.shape == (3, 1741, 1741)
        assert cam.dims == ('S', 'Y', 'X')
        assert cam.dtype == numpy.dtype('uint8')
        assert cam.colortype == 'RGB'
        assert cam.bitspersample == 8
        cam_ref = cam.reference
        assert cam_ref is not None
        assert cam_ref.shape == (3, 1012, 1024)
        assert cam_ref.dims == ('C', 'Y', 'X')
        assert cam_ref.dtype == numpy.dtype('uint8')
        assert cam_ref.line_roi is None

        # LSM OIR: GrayScale uint16
        lsm = poir[names[1]]
        assert lsm.sizes == {'C': 3, 'Y': 1741, 'X': 1741}
        assert lsm.shape == (3, 1741, 1741)
        assert lsm.dims == ('C', 'Y', 'X')
        assert lsm.dtype == numpy.dtype('<u2')
        assert lsm.colortype == 'GrayScale'
        assert lsm.bitspersample == 16
        lsm_ref = lsm.reference
        assert lsm_ref is not None
        assert lsm_ref.shape == (3, 1012, 1024)
        assert lsm_ref.dims == ('C', 'Y', 'X')
        assert lsm_ref.dtype == numpy.dtype('uint8')
        assert lsm_ref.line_roi is None


def test_mpoir_from_zip():
    """Test MpoirFile from .mpoir ZIP: 3 groups, 3 fields, reads OIR data."""
    fname = (
        DATA
        / 'zenodo-22017632/07_multi_position'
        / 'multi_position_3_fields.mpoir'
    )
    if not fname.exists():
        pytest.skip(reason=f'{fname} not found')
    with MpoirFile(fname) as mpoir:
        str(mpoir)
        repr(mpoir)
        assert not mpoir.closed
        assert mpoir.filepath == os.path.abspath(fname)
        assert mpoir.dirname == os.path.abspath(fname.parent)
        assert mpoir.filename == 'multi_position_3_fields.mpoir'
        assert mpoir.name == 'multi_position_3_fields.mpoir'
        assert mpoir.stage_overlap == 20
        assert mpoir.map_image == 'Map_A01.oir'
        assert mpoir.xml_metadata.startswith('<?xml')
        assert len(mpoir.groups) == 3
        assert len(mpoir) == 3
        for group in mpoir.groups:
            assert isinstance(group, OirGroup)
            assert not group.stitching
            assert group.stitch_image is None
            assert group.num_x_areas == 1
            assert group.num_y_areas == 1
            assert len(group.areas) == 1
            area = group.areas[0]
            assert isinstance(area, OirArea)
            assert area.poir_file is not None
            assert area.poir_file.endswith('.poir')
        for name, poir in mpoir.items():
            assert name.endswith('.poir')
            assert isinstance(poir, PoirFile)
            assert poir.filepath == ''
            assert poir.filename == ''
            assert poir.dirname == ''
            assert poir.name == name
            assert len(poir) > 0
            oir = next(iter(poir.values()))
            assert isinstance(oir, OirFile)
            data = oir.asarray()
            assert data.shape == oir.shape
    assert mpoir.closed


def test_mpoir_from_omp2info():
    """Test MpoirFile from matl.omp2info file."""
    fname = DATA / 'zenodo-22017632/07_multi_position/mpoir/matl.omp2info'
    if not fname.exists():
        pytest.skip(reason=f'{fname} not found')
    with MpoirFile(fname) as mpoir:
        assert len(mpoir.groups) == 3
        assert len(mpoir) == 3
        assert mpoir.filepath == os.path.abspath(fname)
        assert mpoir.dirname == os.path.abspath(fname.parent)
        assert mpoir.filename == 'matl.omp2info'
        assert mpoir.name == fname.parent.name
        for poir in mpoir.values():
            assert isinstance(poir, PoirFile)


def test_mpoir_stitch_merged_only():
    """Test MpoirFile stitch merged only: 1 group, stitching=True, 1 field."""
    fname = DATA / 'zenodo-22017632/08_stitch_merged_only/matl.omp2info'
    if not fname.exists():
        pytest.skip(reason=f'{fname} not found')
    with MpoirFile(fname) as mpoir:
        assert len(mpoir.groups) == 1
        group = mpoir.groups[0]
        assert group.stitching
        assert group.stitch_image == '260818_1715_002_G001.poir'
        assert group.num_x_areas == 2
        assert group.num_y_areas == 2
        assert len(group.areas) == 4
        for area in group.areas:
            assert area.poir_file is None  # no per-area images, merged only
        assert list(mpoir) == ['260818_1715_002_G001.poir']
        poir = mpoir['260818_1715_002_G001.poir']
        assert isinstance(poir, PoirFile)
        assert len(poir) > 0


def test_mpoir_stitch_per_area():
    """Test MpoirFile stitch per area."""
    # 1 group, 5 fields (1 stitch + 4 tiles)
    fname = DATA / 'zenodo-22017632/09_stitch_per_area/matl.omp2info'
    if not fname.exists():
        pytest.skip(reason=f'{fname} not found')
    with MpoirFile(fname) as mpoir:
        assert len(mpoir.groups) == 1
        group = mpoir.groups[0]
        assert group.stitching
        assert group.stitch_image == '260819_1445_000_G001.poir'
        assert group.num_x_areas == 2
        assert group.num_y_areas == 2
        assert len(group.areas) == 4
        for area in group.areas:
            assert area.poir_file is not None
        # stitch image first, then 4 per-area tiles
        names = list(mpoir)
        assert names[0] == '260819_1445_000_G001.poir'
        assert len(names) == 5
        for name in names:
            assert isinstance(mpoir[name], PoirFile)


@pytest.mark.parametrize('memmap', [False, True])
def test_imread(memmap):
    """Test imread."""
    fname = (
        DATA
        / 'imagesc-105684'
        / '1202-interval_30sec_sequence_frame_z stack.oir'
    )

    data = imread(
        fname, multifile=False, memmap=memmap, squeeze=True, asxarray=True
    )
    assert data.sizes == {'T': 5, 'Z': 8, 'C': 2, 'Y': 512, 'X': 512}
    assert numpy.sum(data.data, dtype=numpy.uint64) == 9336857875


def test_imread_poir_default():
    """Test imread returns first OIR when name is not specified."""
    fname = DATA / 'stitch.poir'
    data = imread(fname, asxarray=True)
    assert data.sizes == {'S': 3, 'Y': 1741, 'X': 1741}


def test_imread_poir_by_index():
    """Test imread selects OIR from POIR by index."""
    fname = DATA / 'stitch.poir'
    data0 = imread(fname, name=0, asxarray=True)
    data1 = imread(fname, name=1, asxarray=True)
    assert data0.sizes == {'S': 3, 'Y': 1741, 'X': 1741}
    assert data1.sizes == {'C': 3, 'Y': 1741, 'X': 1741}
    assert data0.shape != data1.shape or not numpy.array_equal(data0, data1)


def test_imread_poir_by_name():
    """Test imread selects OIR from POIR by name."""
    fname = DATA / 'stitch.poir'
    data = imread(fname, name='Stitch_A01_G001^XY_Camera.oir', asxarray=True)
    assert data.sizes == {'S': 3, 'Y': 1741, 'X': 1741}


def test_imread_empty_poir():
    """Test imread raises error for POIR without any OIR members."""
    fname = DATA / 'empty.poir'
    with pytest.raises(OirFileError, match='contains no OIR files'):
        imread(fname)


@pytest.mark.skipif(
    not hasattr(sys, '_is_gil_enabled'), reason='Python < 3.13'
)
def test_gil_enabled():
    """Test that GIL state is consistent with build configuration."""
    assert sys._is_gil_enabled() != sysconfig.get_config_var('Py_GIL_DISABLED')


@pytest.mark.parametrize(
    'fname',
    glob.glob('**/*.oir', root_dir=DATA, recursive=True),
)
def test_glob(fname):
    """Test read all OIR files."""
    if 'defective' in fname:
        pytest.xfail(reason='file is marked defective')
    fname = DATA / fname
    with OirFile(fname) as oir:
        str(oir)
        repr(oir)
        assert oir.dtype.kind in ('u', 'f')
        data = oir.asarray()
        assert data.shape == oir.shape
        assert data.dtype == oir.dtype
        xa = oir.asxarray()
        assert isinstance(xa, DataArray)
        assert xa.shape == oir.shape
        assert xa.dims == oir.dims


@pytest.mark.parametrize(
    'fname',
    glob.glob('**/*.poir', root_dir=DATA, recursive=True),
)
def test_glob_poir(fname):
    """Test read all POIR files."""
    if 'empty' in fname:
        pytest.skip(reason='file is marked empty')
    fname = DATA / fname
    with PoirFile(fname) as poir:
        str(poir)
        repr(poir)
        assert len(poir) > 0
        for name, oir in poir.items():
            assert name
            assert isinstance(oir, OirFile)
            assert oir.dtype.kind in ('u', 'f')
            data = oir.asarray()
            assert data.shape == oir.shape
            assert data.dtype == oir.dtype


@pytest.mark.parametrize(
    'fname',
    glob.glob('**/*.mpoir', root_dir=DATA, recursive=True),
)
def test_glob_mpoir(fname):
    """Test read all MPOIR files."""
    fname = DATA / fname
    with MpoirFile(fname) as mpoir:
        str(mpoir)
        repr(mpoir)
        assert len(mpoir) > 0
        assert len(mpoir.groups) > 0
        for name, poir in mpoir.items():
            assert name
            assert isinstance(poir, PoirFile)
            assert len(poir) > 0


if __name__ == '__main__':
    import warnings

    # warnings.simplefilter('always')
    warnings.filterwarnings('ignore', category=ImportWarning)
    argv = sys.argv
    argv.append('--cov-report=html')
    argv.append('--cov=oirfile')
    argv.append('--verbose')
    sys.exit(pytest.main(argv))

# mypy: allow-untyped-defs
# mypy: check-untyped-defs=False
