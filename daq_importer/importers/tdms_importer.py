from collections import Counter

import numpy as np
from nptdms import TdmsFile
import pandas as pd
from ..base_importer import BaseImporter


class TDMSImporter(BaseImporter):
    """Importer for LabVIEW .tdms files."""

    def load(self, file_path: str) -> pd.DataFrame:
        """
        Load all channels of a TDMS file into a pandas DataFrame.

        If every channel has waveform timing, the index is time in seconds and
        channels with different rates are matched by time. Otherwise the index
        is the sample number. A channel name that is used in more than one group
        becomes "group/channel".

        :param file_path: Path to the .tdms file.
        :return: DataFrame containing the extracted channels.
        """
        tdms_file = TdmsFile.read(file_path)
        channels = [ch for group in tdms_file.groups() for ch in group.channels() if len(ch)]
        if not channels:
            raise ValueError(f"No channels with data in TDMS file: {file_path}")

        names = Counter(ch.name for ch in channels)
        times = self._time_tracks(channels)
        columns = {}
        for channel, time in zip(channels, times):
            name = channel.name if names[channel.name] == 1 else f"{channel.group_name}/{channel.name}"
            columns[name] = pd.Series(channel[:], index=time)
        return pd.DataFrame(columns)

    def _time_tracks(self, channels) -> list:
        """Return the time in seconds of each channel, or None for each if any has no timing."""
        if not all(ch.properties.get("wf_increment", 0) > 0 for ch in channels):
            return [None] * len(channels)

        # Channels can start at different times. Count from the earliest start.
        starts = [ch.properties.get("wf_start_time") for ch in channels]
        if any(start is None for start in starts):
            delays = [0.0] * len(channels)
        else:
            first = min(starts)
            delays = [(start - first) / np.timedelta64(1, "s") for start in starts]

        # Rounded to 1 ns so that equal times from different rates match exactly
        return [
            np.round(
                delay
                + ch.properties.get("wf_start_offset", 0.0)
                + np.arange(len(ch)) * ch.properties["wf_increment"],
                9,
            )
            for ch, delay in zip(channels, delays)
        ]
