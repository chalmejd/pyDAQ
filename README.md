# pyDAQ

Load data acquisition files into a pandas DataFrame.

```python
from daq_importer.daq_reader import DAQReader

df = DAQReader("run.tdms").load_data()
```

| Extension | Index | Notes |
| --- | --- | --- |
| `.csv` | row number | comma separated, UTF-8 or Windows cp1252 |
| `.mat` | sample number | all versions; struct fields become `struct.field`, matrix columns `name_0`, `name_1`; vectors of different lengths are padded with NaN |
| `.tdms` | time in seconds, or sample number if any channel has no waveform timing | a name used in several groups becomes `group/channel` |
| `.mdf`, `.mf4` | time in seconds | |
| `.dxd`, `.dxz` | time in seconds | |
| `.asc`, `.blf` | row number | one row per CAN message |
| `.xdf` | sample number | each stream has its own `_Timestamps` column |

## Setup and tests

```
pip install -r requirements.txt
python -m unittest daq_importer.tests.test_importers
```
