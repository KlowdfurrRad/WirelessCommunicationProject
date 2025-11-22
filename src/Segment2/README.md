# Short Run Instructions

A short set of steps to create a virtual environment, install dependencies, and run the 8-PSK dashboard script in this workspace.

**Prerequisites**
- Python 3.8+ installed and available on `PATH`.
- On Windows: PowerShell is the default shell used in these examples.

**Create and activate a virtual environment (PowerShell)**

```powershell
# create venv in project folder
python -m venv venv

# activate the venv (dot-source so variables persist in the session)
. .\venv\Scripts\Activate.ps1
```

If PowerShell prevents script execution, allow local scripts for the current user (run in an elevated or normal PowerShell as needed):

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

**Install dependencies**

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

**Run the dashboard**

```powershell
# run the provided 8-PSK dashboard
python ser_snr_to_fo.py
```
