"""Offline tests. Every sample file is made in a temporary folder."""
import os
import struct
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import can
import h5py
import numpy as np
import pandas as pd
import scipy.io
from asammdf import MDF, Signal
from nptdms import ChannelObject, TdmsWriter

from daq_importer.daq_reader import DAQReader

TIME = np.arange(5) * 0.1


class ImporterTestCase(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def path(self, name):
        return str(self.folder / name)

    def load(self, name):
        return DAQReader(self.path(name)).load_data()


class TestReader(ImporterTestCase):
    def test_unknown_extension(self):
        with self.assertRaises(ValueError):
            DAQReader("run.xyz")

    def test_accepts_pathlib_path(self):
        (self.folder / "run.csv").write_text("time,rpm\n0,1\n")
        self.assertEqual(len(DAQReader(self.folder / "run.csv").load_data()), 1)


class TestCSV(ImporterTestCase):
    def test_utf8_and_windows_encoding(self):
        for encoding in ("utf-8", "cp1252"):
            with self.subTest(encoding):
                Path(self.path("run.csv")).write_text("time,temp °C\n0,21\n", encoding=encoding)
                self.assertEqual(list(self.load("run.csv").columns), ["time", "temp °C"])


class TestMAT(ImporterTestCase):
    def save(self, **variables):
        scipy.io.savemat(self.path("run.mat"), variables)
        return self.load("run.mat")

    def save_v73(self, **variables):
        """Write the HDF5 layout MATLAB uses for v7.3: arrays are transposed."""
        with h5py.File(self.path("run.mat"), "w", userblock_size=512) as f:
            for name, value in variables.items():
                is_text = isinstance(value, str)
                if is_text:
                    value = np.array([[ord(c) for c in value]], dtype=np.uint16)
                data = f.create_dataset(name, data=np.atleast_2d(value).T)
                data.attrs["MATLAB_class"] = np.bytes_("char" if is_text else "double")
        header = b"MATLAB 7.3 MAT-file".ljust(124) + struct.pack("<H", 0x200) + b"IM"
        with open(self.path("run.mat"), "r+b") as f:
            f.write(header)
        return self.load("run.mat")

    def test_vectors_and_scalars(self):
        for save in (self.save, self.save_v73):
            with self.subTest(save.__name__):
                df = save(time=TIME.reshape(-1, 1), rpm=TIME.reshape(-1, 1) * 10, fs=10.0, title="run 1")
                self.assertEqual(df.shape, (5, 4))
                np.testing.assert_allclose(df["rpm"], TIME * 10)
                self.assertTrue((df["fs"] == 10).all())
                self.assertTrue((df["title"] == "run 1").all())

    def test_matrix_becomes_one_column_per_channel(self):
        acc = np.arange(15.0).reshape(5, 3)
        for save in (self.save, self.save_v73):
            for matrix in (acc, acc.T):
                with self.subTest(save.__name__, shape=matrix.shape):
                    df = save(time=TIME.reshape(-1, 1), acc=matrix)
                    np.testing.assert_allclose(df[["acc_0", "acc_1", "acc_2"]], acc)

    def test_different_lengths_are_padded(self):
        df = self.save(time=TIME, slow=np.arange(3.0))
        self.assertEqual(len(df), 5)
        np.testing.assert_allclose(df["slow"], [0, 1, 2, np.nan, np.nan])

    def test_struct_fields(self):
        df = self.save(run={"time": TIME, "rpm": TIME * 2})
        self.assertEqual(sorted(df.columns), ["run.rpm", "run.time"])

    def test_struct_fields_v73(self):
        df = self.save_v73(**{"run/time": TIME.reshape(-1, 1), "run/rpm": TIME.reshape(-1, 1)})
        self.assertEqual(sorted(df.columns), ["run.rpm", "run.time"])

    def test_only_scalars(self):
        self.assertEqual(self.save(a=1.0, b=2.0).to_dict("records"), [{"a": 1.0, "b": 2.0}])


class TestCAN(ImporterTestCase):
    def test_asc_and_blf_in_either_case(self):
        for name in ("a.asc", "b.ASC", "c.blf", "d.BLF"):
            with self.subTest(name):
                writer = can.BLFWriter if name.lower().endswith("blf") else can.ASCWriter
                with writer(self.path(name)) as log:
                    log.on_message_received(can.Message(timestamp=1.0, arbitration_id=0x123, is_extended_id=False, data=[1, 255]))
                df = self.load(name)
                self.assertEqual(df["CAN_ID"].tolist(), [0x123])
                self.assertEqual(df["Data"].tolist(), ["01 FF"])


class TestTDMS(ImporterTestCase):
    def save(self, *channels):
        with TdmsWriter(self.path("run.tdms")) as f:
            f.write_segment([ChannelObject(g, n, np.asarray(d, float), p) for g, n, d, p in channels])
        return self.load("run.tdms")

    def test_rates_are_matched_by_time(self):
        df = self.save(
            ("Fast", "rpm", [0, 1, 2, 3, 4, 5, 6], {"wf_increment": 0.1, "wf_start_offset": 0.0}),
            ("Slow", "temp", [20, 21, 22], {"wf_increment": 0.3, "wf_start_offset": 0.0}),
        )
        self.assertEqual(len(df), 7)
        self.assertEqual(df["temp"].dropna().to_dict(), {0.0: 20, 0.3: 21, 0.6: 22})

    def test_start_times_are_used(self):
        start = np.datetime64("2025-01-01T00:00:00", "us")
        df = self.save(
            ("A", "a", [1, 2], {"wf_increment": 1.0, "wf_start_offset": 0.0, "wf_start_time": start}),
            ("B", "b", [3, 4], {"wf_increment": 1.0, "wf_start_offset": 0.0, "wf_start_time": start + np.timedelta64(1, "s")}),
        )
        self.assertEqual(df["b"].dropna().to_dict(), {1.0: 3, 2.0: 4})

    def test_same_name_in_two_groups(self):
        df = self.save(("G1", "rpm", [1, 2], {}), ("G2", "rpm", [3, 4], {}), ("G2", "oil", [5, 6], {}))
        self.assertEqual(list(df.columns), ["G1/rpm", "G2/rpm", "oil"])
        self.assertEqual(df.index.tolist(), [0, 1])

    def test_file_without_channels(self):
        Path(self.path("run.tdms")).write_text("not a tdms file")
        with self.assertRaisesRegex(ValueError, "No channels"):
            self.load("run.tdms")


class TestMDF(ImporterTestCase):
    def test_load(self):
        with MDF(version="4.10") as mdf:
            mdf.append([Signal(np.arange(5.0), TIME, name="rpm")])
            mdf.save(self.path("run.mf4"))
        df = self.load("run.mf4")
        self.assertEqual(df["rpm"].tolist(), [0, 1, 2, 3, 4])
        os.remove(self.path("run.mf4"))  # fails on Windows if the file is still open


class TestDXD(ImporterTestCase):
    def test_channels_with_the_same_name_are_both_kept(self):
        """Uses a stand-in for the open file: a real .dxd can't be made here."""
        class Channel:
            def __init__(self, name, value):
                self.name, self.value = name, value

            def series(self):
                return pd.Series([self.value] * 2, index=[0.0, 0.1], name=self.name)

        by_position = [Channel("T", 1.0), Channel("T", 2.0), Channel("P", 3.0)]
        data_file = mock.MagicMock(channels=by_position)
        data_file.__enter__.return_value = data_file
        with mock.patch("dwdatareader.open", return_value=data_file):
            df = self.load("run.dxd")
        self.assertEqual(df.iloc[0].to_dict(), {"T": 1.0, "T_1": 2.0, "P": 3.0})


class TestXDF(ImporterTestCase):
    def load_streams(self, *streams):
        made = [
            {"info": {"name": [name]}, "time_series": np.full((n, 2), float(n)), "time_stamps": np.arange(n) / n}
            for name, n in streams
        ]
        with mock.patch("pyxdf.load_xdf", return_value=(made, {})):
            return self.load("run.xdf")

    def test_streams_with_different_lengths(self):
        df = self.load_streams(("Dyno", 4), ("Temps", 2))
        self.assertEqual(len(df), 4)
        self.assertEqual(df["Temps_Signal_0"].dropna().tolist(), [2.0, 2.0])
        self.assertIn("Dyno_Timestamps", df)

    def test_streams_with_the_same_name(self):
        df = self.load_streams(("Dyno", 4), ("Dyno", 2))
        self.assertIn("Dyno_1_Signal_0", df)
        self.assertEqual(df.shape, (4, 6))


if __name__ == "__main__":
    unittest.main()
