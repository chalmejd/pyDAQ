import pandas as pd
import pyxdf
from ..base_importer import BaseImporter
from ..utils.frame_utils import pad_to_frame, unique_name


class XDFImporter(BaseImporter):
    """Importer for AVL XDF files."""

    def load(self, file_path: str) -> pd.DataFrame:
        """
        Load data from an AVL XDF file into a pandas DataFrame.

        Shorter streams are padded with NaN at the end. Rows are matched by
        sample number, so use each stream's own timestamps column.

        :param file_path: Path to the .xdf file.
        :return: DataFrame containing the extracted signals.
        """
        try:
            streams, _ = pyxdf.load_xdf(file_path)

            # Flatten the XDF structure into a single DataFrame. Streams can have
            # different rates, so each one keeps its own timestamps column.
            data = {}
            names = set()
            for number, stream in enumerate(streams):
                name = stream["info"]["name"][0] or f"Stream_{number}"
                name = unique_name(name, names)
                names.add(name)

                # Store each signal of the stream in a separate column
                for i, signal in enumerate(zip(*stream["time_series"])):
                    data[f"{name}_Signal_{i}"] = signal
                data[f"{name}_Timestamps"] = stream["time_stamps"]

            return pad_to_frame(data)

        except Exception as e:
            raise ValueError(f"Error loading XDF file: {e}")
