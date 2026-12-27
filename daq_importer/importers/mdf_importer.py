from asammdf import MDF
import pandas as pd
from ..base_importer import BaseImporter

class MDFImporter(BaseImporter):
    def load(self, file_path: str) -> pd.DataFrame:
        with MDF(file_path) as mdf:
            return mdf.to_dataframe()
