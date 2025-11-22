# Provided
- modulation_CFO_TO2_FSK.py

- modulation_CFO_TO3_QAM.py

- ModulationClassification.py

- ModulationClassification.py

- First two pertain the user interface to observe noise, frequency offset, and timing offset affect on model

- Last two pertain to the classification of modulation schemes based on symbols

# Setup

## Create a virtual environment

- macOS / Linux (bash/zsh):
```bash
python3 -m venv .venv
```

- Windows (PowerShell):
```powershell
python -m venv .venv
```

## Activate the virtual environment

- macOS / Linux:
```bash
source .venv/bin/activate
```

- Windows (PowerShell):
```powershell
.venv\Scripts\Activate.ps1
```
If PowerShell blocks activation, run:
```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

- Windows (Command Prompt):
```cmd
.venv\Scripts\activate.bat
```

After activation the shell prompt will change to show the environment name (e.g., `(.venv)`).

## Install dependencies
```bash
pip install -r requirements.txt
```

**1) Run the FSK UI script**

This launches the FSK modulation CFO + TO + AWGN demo UI demo script.

```bash
python ./Symbol_Classification_UI/modulation_CFO_TO2_FSK.py
```

**2) Run the QAM UI script**

This launches the QAM modulation CFO + TO + AWGN demo UI script (file is named `modulation_CFO_TO3_QAM.py`).

```bash
python ./Symbol_Classification_UI/modulation_CFO_TO3_QAM.py
```

**3) Run the Modulation Classification script**

```bash
cd ModulationClassification
python ModulationClassification.py
```

- This will generate plots and accuracy csv in `run_<date>_<time>` folder
- There will be a confusion matrix folder and a receiver constellation diagram folder
- The csv will be present `model_accuracy_log.csv`

## Deactivate the virtual environment
```bash
deactivate
```
