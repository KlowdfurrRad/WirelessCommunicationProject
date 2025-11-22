# ProjectSubmittables — `src` directory

This file documents the structure and main files inside the `src/` folder for the project submittables.

Overview
-
- The `src/` folder contains three segment directories (`Segment1`, `Segment2`, `Segment3`) used for the project deliverables, plus this `README.md`.

Directory structure
-
- `Segment1/`
	- `README.md`
	- `requirements.txt`
	- `ModulationClassification/`
		- `ModulationClassification.py`
		- `ModulationClassificationVoting.py`
		- `run_<ID>`
			- `model_accuracy_log.csv`
			- `confusion_matrices/`
			- `constellations/`
        - These run directories contain plots and accuracy scores for different runs on hyperparameters of max depth in XGB
	- `Symbol_Classification_UI/`
		- `modulation_CFO_TO2_FSK.py`
		- `modulation_CFO_TO3_QAM.py`

- `Segment2/`
	- `README.md`
	- `requirements.txt`
	- `ser_snr_to_fo.py`
    - This pertains (mostly) to the SER vs SNR analysis in report

- `Segment3/`
	- `README.md`
	- `requirements.txt`
	- `resnet.py`
    - This pertains (mostly) to CFO estimation of report  

Notes
- Each subdirectory has its own requirements.txt provided for running the python scripts.