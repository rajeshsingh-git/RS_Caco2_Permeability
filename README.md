# Uncertainity-Aware Prediction of Caco-2 Apparent Permeability
## RS Caco2 Permeability

#### Standalone Caco-2 permeability model and dashboard
Predict small-molecule Caco-2 apparent permeability with the bundled 'RS Caco2 Permeability' model. The package provides a local dashboard and a command-line predictor. Both run offline once the Python environment is installed.

Bundled checkpoint · `v20261204T163918-13305db1`

## Install

Use Python 3.11. Run these commands from the repository root on Linux or macOS.

~~~bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
~~~

On Windows PowerShell, create the environment with py -3.11. Use .venv\Scripts\python.exe in place of python in the examples below.

~~~powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
~~~

## Dashboard

Start the dashboard with the environment's Python and open the local address shown in the terminal. [Open the dashboard](http://127.0.0.1:8771/)

~~~bash
python dashboard.py
~~~

Upload a chemistry file, run the prediction, and download the CSV or SDF. The preview shows up to 100 rows. Use python dashboard.py --port 8772 to choose another local port.

## Command line

From the repository root, try the included example.

~~~bash
python predict.py examples/compounds.csv
~~~

The CLI writes compounds_RS_caco2.csv and compounds_RS_caco2.sdf to the directory where you ran the command. To run it from another directory, use the full path to predict.py. To choose the output directory or specify a custom CSV structure column, use the options below.

~~~bash
python predict.py molecules.csv --smiles-column Structure --output-dir results
python predict.py molecules.sdf --output-dir results
~~~

The output directory is created if necessary. Repeated runs append a numeric suffix when an output name already exists.

Inputs can be CSV, SDF, MOL or SMILES text. CSV requires a header with a SMILES column or the name supplied with --smiles-column. SMILES text accepts one structure per line with an optional name. A batch may contain up to 5,000 records and occupy up to 20 MiB.

CSV retains the input fields and records invalid structures with a reason. SDF exports parseable structures and preserves supplied coordinates. Both formats add RS_ fields for the point prediction, nominal 90% interval, and applicability. The primary prediction is log₁₀ Papp in cm/s. A separate field reports Papp in cm/s. Applicability uses maximum Tanimoto similarity of at least 0.35 and a descriptor-distance cutoff.

## Bundled model

The checkpoint is RS Caco-2 ensemble v1 (v20261204T163918-13305db1). The files in model/ contain its serialized estimators and the reference fingerprints and descriptors used for inference. Keep the manifest and every part together. The loader checks the SHA-256 checksum before loading the artifact. Each part is 24 MiB or smaller for browser upload to GitHub. [GitHub file limits](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github)

The training lineage includes Caco-2 data attributed to Wang et al. and an OpenADMET ChEMBL 35 derivative. [Wang dataset reference](https://tdcommons.ai/single_pred_tasks/adme/#caco-2-cell-effective-permeability-wang-et-al) · [ChEMBL 35](https://doi.org/10.6019/CHEMBL.database.35) · [OpenADMET ChEMBL catalog](https://github.com/OpenADMET/data-catalogs/blob/main/catalogs/activities/CHEMBL_CACO2/CATALOG_ChEMBL35_Caco2_permeability.yaml)
