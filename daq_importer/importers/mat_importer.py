import logging

import h5py
import numpy as np
import pandas as pd
import scipy.io
from scipy.io.matlab import mat_struct

from ..base_importer import BaseImporter
from ..utils.frame_utils import pad_to_frame, unique_name

logger = logging.getLogger(__name__)


class MATImporter(BaseImporter):
    """Importer for MATLAB .mat files (supports v7.3+ and older versions)."""

    def load(self, file_path: str) -> pd.DataFrame:
        """
        Load data from a MATLAB .mat file into a pandas DataFrame.

        - Struct fields become columns named "struct.field".
        - Matrices become one column per channel: "name_0", "name_1", ...
        - Scalars and text are repeated on every row.
        - Vectors of different lengths are padded with NaN at the end. Rows are
          then matched by sample number, so use each signal's own time vector.

        :param file_path: Path to the .mat file.
        :return: DataFrame containing the extracted data.
        """
        try:
            # Try loading with SciPy (works for v7.2 and older)
            try:
                mat_data = scipy.io.loadmat(file_path, struct_as_record=False, squeeze_me=True)
                return self._to_frame(self._flatten_mat_data(mat_data))
            except NotImplementedError:
                pass  # If scipy fails, fall back to h5py

            # Use h5py for MATLAB v7.3+ files
            with h5py.File(file_path, "r") as mat_data:
                return self._to_frame(self._flatten_hdf5_data(mat_data))

        except Exception as e:
            raise ValueError(f"Error loading MAT file: {e}")

    def _flatten_mat_data(self, mat_data: dict) -> dict:
        """Collect the variables of a v7.2 or older file, with structs flattened."""
        variables = {}

        def add(name, value):
            if isinstance(value, mat_struct):
                for field in value._fieldnames:
                    add(f"{name}.{field}", getattr(value, field))
            else:
                variables[name] = np.asarray(value)

        for name, value in mat_data.items():
            if not name.startswith("__"):
                add(name, value)
        return variables

    def _flatten_hdf5_data(self, mat_data: h5py.File) -> dict:
        """Collect the variables of a v7.3+ file, with structs flattened."""
        variables = {}

        def add(path, obj):
            # "#refs#" and "#subsystem#" are MATLAB's internal storage
            if path.startswith("#") or not isinstance(obj, h5py.Dataset):
                return
            name = path.replace("/", ".")
            if obj.dtype.hasobject:
                logger.warning("Skipped %s: cell arrays in v7.3 files are not supported", name)
                return
            if obj.attrs.get("MATLAB_empty", 0):
                variables[name] = np.array([])
                return
            # MATLAB stores arrays column first, so HDF5 shows them transposed
            value = np.squeeze(obj[()].T)
            if obj.attrs.get("MATLAB_class") == b"char" and value.ndim < 2:
                value = np.asarray("".join(chr(code) for code in np.atleast_1d(value)))
            variables[name] = value

        mat_data.visititems(add)
        return variables

    def _to_frame(self, variables: dict) -> pd.DataFrame:
        """Turn the variables into columns of one DataFrame, in file order."""
        vector_lengths = {v.size for v in variables.values() if v.ndim == 1}
        columns = {}

        for name, value in variables.items():
            if value.ndim < 2:
                columns[unique_name(name, columns)] = value
            elif value.ndim == 2:
                # Samples run down the rows, unless only the other side matches a vector
                if value.shape[0] not in vector_lengths and value.shape[1] in vector_lengths:
                    value = value.T
                for i in range(value.shape[1]):
                    columns[unique_name(f"{name}_{i}", columns)] = value[:, i]
            else:
                logger.warning("Skipped %s: arrays with %d dimensions are not supported", name, value.ndim)

        rows = max((v.size for v in columns.values() if v.ndim == 1), default=1)
        return pad_to_frame({
            name: np.repeat(value, rows) if value.ndim == 0 else value
            for name, value in columns.items()
        })
