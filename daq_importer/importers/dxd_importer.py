import dwdatareader as dw
import pandas as pd
from ..base_importer import BaseImporter
from ..utils.frame_utils import unique_name

class DXDImporter(BaseImporter):
    def load(self, file_path: str) -> pd.DataFrame:
        with dw.open(file_path) as dataFile:
            # Go through the channels themselves: looking them up by name always
            # returns the first one when two channels share a name.
            data = {}
            for channel in dataFile.channels:
                data[unique_name(channel.name, data)] = channel.series()
            return pd.DataFrame(data)
