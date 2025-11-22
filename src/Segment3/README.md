# Universal CFO Estimation with IQ-ResNet

This project implements a deep-learning–based **Carrier Frequency Offset (CFO)** estimator using a compact 1D ResNet architecture (“IQ-ResNet”).  
The system generates synthetic communication signals of different modulationms, applies RRC filtering, CFO rotation, channel effects, noise, and trains a neural network to directly regress the CFO from raw IQ samples.

This implementation follows the methodology described in the reference paper included in this repository.

---

## 📦 Features
- Automatic data generation with:
  - RRC pulse shaping  
  - AWGN or Rayleigh channel  
  - Random CFO in range [-0.2, 0.2]
  - SNR sweep from –20 to 30 dB
- Multi-modulation universal estimator
- Residual CNN architecture for 1D IQ data
- Compares performance with:
  - Kay estimator  
  - Squared Kay estimator (Kay²)

---

##  Execution

### **1. Install Dependencies**
```bash
pip install -r requirements.txt
```

### **2. Run**
```bash
python resnet.py
```

