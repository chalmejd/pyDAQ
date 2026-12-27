import pandas as pd
from ..base_importer import BaseImporter


class CSVImporter(BaseImporter):
    def load(self, file_path: str) -> pd.DataFrame:
        try:
            try:
                return pd.read_csv(file_path)
            except UnicodeDecodeError:
                # Windows programs often save units such as °C as cp1252
                return pd.read_csv(file_path, encoding="cp1252")
        except Exception as e:
            raise ValueError(f"Error loading CSV file: {e}")
