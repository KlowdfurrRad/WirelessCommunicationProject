"""
ser_snr_psk_with_FO_TO.py

Compare Classical Matched Filter Detection vs XGBoost Classifier
for M-PSK under:
    - AWGN
    - Random Frequency Offset (FO)
    - Random Timing Offset (TO)

FO range is limited so that rotation < Δθ/2.
TO range kept small: ±0.1 Ts (can tune).

Produces SER and BER vs SNR curves for M = 4, 8, 16 (For PSK and PAM). M = 4, 16 (For QAM)


Dependencies:
    pip install numpy matplotlib scikit-learn xgboost
"""

import numpy as np
import matplotlib.pyplot as plt
from xgboost import XGBClassifier
from sklearn.preprocessing import StandardScaler
import math
import time
import matplotlib.gridspec as gridspec
import numpy as np

# ===============================================================
#              CONSTELLATION GENERATORS (GENERIC)
# ===============================================================

def make_qam_constellation(M):
    """
    Generates a square QAM constellation for M-QAM.
    M must be a perfect square (4,16,64,...).
    
    Returns:
        A : (M,2) array of (I,Q) points
        bit_labels : list of bit strings of length log2(M)
    Normalized to unit average energy.
    """
    
    m = int(np.sqrt(M))
    assert m * m == M, "M must be a perfect square for square QAM."

    # Coordinates: symmetrical odd integers: e.g., [-3, -1, +1, +3] for m=4
    coords = np.arange(-(m-1), m, 2)

    # Meshgrid for square lattice
    xv, yv = np.meshgrid(coords, coords)
    points = np.vstack([xv.ravel(), yv.ravel()]).T.astype(float)
    
    # Normalize to unit average energy
    Es = np.mean(points[:,0]**2 + points[:,1]**2)
    points = points / np.sqrt(Es)

    # Bit labels (binary counting)
    bit_width = int(np.ceil(np.log2(M)))
    bit_labels = [format(i, f'0{bit_width}b') for i in range(M)]
    
    return points, bit_labels


def make_pam_constellation(M):
    """
    M-PAM on real axis, mapped to 2D with zero imaginary.
    Returns (M,2), bit_labels normalized to unit energy.
    """
    coords = np.arange(-(M-1), (M), 2)
    points = coords.reshape(-1,1).astype(float)
    # normalize to unit average energy
    Es = np.mean(points[:,0]**2)
    points = np.hstack([points/np.sqrt(Es), np.zeros((M,1))])
    bit_width = int(np.ceil(np.log2(M)))
    bit_labels = [format(i, f'0{bit_width}b') for i in range(M)]
    return points, bit_labels

def make_mpsk_constellation(M):
    """
    Returns A of shape (M,2) and bit labels.
    A[k] = [cos(2πk/M), sin(2πk/M)]
    """
    thetas = 2*np.pi*np.arange(M)/M
    A = np.c_[np.cos(thetas), np.sin(thetas)]
    bit_width = int(np.ceil(np.log2(M)))
    bit_labels = [format(k, f'0{bit_width}b') for k in range(M)]
    return A, bit_labels


# ===============================================================
#              IMPAIRMENT FUNCTIONS
# ===============================================================

def apply_FO(a, phi):
    """
    Rotate vector 'a' in 2D by angle phi.
    """
    R = np.array([
        [np.cos(phi), -np.sin(phi)],
        [np.sin(phi),  np.cos(phi)]
    ])
    return R @ a


def apply_TO(a, tau_frac):
    """
    Simple TO masking: shrink toward 0 as proxy for distortion.
    Real TO distorts sampling; here we approximate TO as:
        a_TO = (1 - |tau|) * a
    for small |tau| < 0.1.

    For ML demonstration this is enough to degrade MF.
    """
    scale = max(0.0, 1.0 - abs(tau_frac))
    return scale * a


# ===============================================================
#              AWGN + FO + TO DATA GENERATION
# ===============================================================

def generate_sample(A, label, sigma, phi_max, tau_max, rng):
    """
    Generate ONE sample:
        1. True symbol = A[label]
        2. Apply random TO: tau ~ U[-tau_max, tau_max]
        3. Apply random FO: phi ~ U[-phi_max, phi_max]
        4. Add AWGN

    Returns noisy 2D vector.
    """
    a = A[label].copy()

    # Timing offset (light amplitude distortion)
    tau = rng.uniform(-tau_max, tau_max)
    a = apply_TO(a, tau)

    # Frequency offset (rotation)
    phi = rng.uniform(-phi_max, phi_max)
    a = apply_FO(a, phi)

    # AWGN
    noise = rng.normal(0, sigma, size=2)
    return a + noise


def generate_batch(A, n_samples, sigma, phi_max, tau_max, rng):
    """
    Generate a batch of samples with AWGN + FO + TO.
    Return X (n_samples, 2) and labels.
    """
    M = A.shape[0]
    labels = rng.integers(0, M, size=n_samples)
    X = np.zeros((n_samples, 2))
    for i in range(n_samples):
        X[i] = generate_sample(A, labels[i], sigma, phi_max, tau_max, rng)
    return X, labels


# ===============================================================
#              CLASSICAL DETECTOR (MF = nearest symbol)
# ===============================================================

def nearest_symbol(a_hat, A):
    d = np.sum((A - a_hat)**2, axis=1)
    return int(np.argmin(d))


def bit_errors(idx_true, idx_pred, bit_labels):
    errs = 0
    total = 0
    for t, p in zip(idx_true, idx_pred):
        tb = bit_labels[t]
        pb = bit_labels[p]
        total += len(tb)
        for c1, c2 in zip(tb, pb):
            if c1 != c2:
                errs += 1
    return errs, total


# ===============================================================
#              TRAIN CLASSIFIER
# ===============================================================

def train_classifier(A, bit_labels, train_per_sym, sigma_range, phi_max, tau_max, rng):
    """
    Train an XGBoost classifier over:
        sigma ∈ [sigma_min, sigma_max]
        phi   ∈ [-phi_max, +phi_max]
        tau   ∈ [-tau_max, +tau_max]

    Returns (scaler, clf)
    """
    M = A.shape[0]
    total = train_per_sym * M

    X = np.zeros((total, 2))
    y = np.zeros(total, dtype=int)
    idx = 0

    for m in range(M):
        for _ in range(train_per_sym):
            sigma = rng.uniform(*sigma_range)
            X[idx] = generate_sample(A, m, sigma, phi_max, tau_max, rng)
            y[idx] = m
            idx += 1

    scaler = StandardScaler().fit(X)
    Xs = scaler.transform(X)

    clf = XGBClassifier(
        use_label_encoder=False,
        eval_metric='mlogloss',
        max_depth=6,
        n_estimators=300,
        learning_rate=0.08,
        subsample=0.8
    )

    clf.fit(Xs, y)
    return scaler, clf


# ===============================================================
#              EVALUATION (MF vs ML)
# ===============================================================

def evaluate(A, bit_labels, scaler, clf, SNRdB_grid,
             trials_per_point, repeats, phi_max, tau_max, rng):
    """
    For each SNR:
        sigma = sqrt(Es / SNR)
        test MF and ML detection
    """
    M = A.shape[0]
    Es = 1.0  # average symbol energy (PSK unit circle)

    results = {
        "SNRdB": SNRdB_grid,
        "SER_MF": np.zeros_like(SNRdB_grid, float),
        "SER_ML": np.zeros_like(SNRdB_grid, float),
        "BER_MF": np.zeros_like(SNRdB_grid, float),
        "BER_ML": np.zeros_like(SNRdB_grid, float),
    }

    for i, SNRdB in enumerate(SNRdB_grid):
        SNR = 10 ** (SNRdB/10)
        sigma = math.sqrt(Es / SNR)

        ser_mf_vals = []
        ser_ml_vals = []
        ber_mf_vals = []
        ber_ml_vals = []

        for _ in range(repeats):
            X, labels = generate_batch(A, trials_per_point,
                                       sigma, phi_max, tau_max, rng)

            # Classical MF
            preds_mf = np.array([nearest_symbol(x, A) for x in X])

            # ML
            Xs = scaler.transform(X)
            preds_ml = clf.predict(Xs)

            # SER
            ser_mf_vals.append(np.mean(preds_mf != labels))
            ser_ml_vals.append(np.mean(preds_ml != labels))

            # BER
            e1, t1 = bit_errors(labels, preds_mf, bit_labels)
            e2, t2 = bit_errors(labels, preds_ml, bit_labels)
            ber_mf_vals.append(e1/t1)
            ber_ml_vals.append(e2/t2)

        results["SER_MF"][i] = np.mean(ser_mf_vals)
        results["SER_ML"][i] = np.mean(ser_ml_vals)
        results["BER_MF"][i] = np.mean(ber_mf_vals)
        results["BER_ML"][i] = np.mean(ber_ml_vals)

    return results


def plot_constellations_and_SER(results_all, Ms, A_list):
    """
    results_all : list of result dicts (SER results)
    Ms          : list of M values (e.g., [4,8,16])
    A_list      : list of ideal constellation arrays [A_M1, A_M2, A_M3]
                  where A has shape (M,2)
    """

    fig = plt.figure(figsize=(15, 10))
    gs = gridspec.GridSpec(3, 2, width_ratios=[1, 1.4], height_ratios=[1,1,1])
    gs.update(wspace=0.25, hspace=0.35)

    # ------------------------------
    # LEFT SIDE — 3 IDEAL CONSTELLATIONS
    # ------------------------------

    for i, (A, M) in enumerate(zip(A_list, Ms)):
        ax = fig.add_subplot(gs[i, 0])

        # plot ideal constellation
        ax.scatter(A[:,0], A[:,1],
                s=200, facecolors='none', edgecolors='k', linewidths=1.5)

        # === FIXED UNIFORM AXIS LIMITS ===
        ax.set_aspect('equal', 'box')

        # find limits from the *largest* constellation (usually 16-QAM or 16-PSK)
        # Compute global limits once outside loop (recommended)
        # But for simplicity, compute per-M and pad consistently:
        pad = 0.3
        xmin, xmax = A[:,0].min() - pad, A[:,0].max() + pad
        ymin, ymax = A[:,1].min() - pad, A[:,1].max() + pad
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)

        # No numbering / annotations
        # (remove the loop that writes text labels)

        ax.set_title(f"{M}-Point Constellation", fontsize=12)
        ax.grid(True, alpha=0.3)

    # ------------------------------
    # RIGHT SIDE — SER vs SNR graph
    # ------------------------------
    ax_ser = fig.add_subplot(gs[:, 1])  # spans all rows (full height)

    for res, M in zip(results_all, Ms):
        SNRdB = res["SNRdB"]
        ax_ser.semilogy(SNRdB, res["SER_MF"], "o-", label=f"MF M={M}")
        ax_ser.semilogy(SNRdB, res["SER_ML"], "x--", label=f"ML M={M}")

    ax_ser.set_xlabel("SNR (dB)")
    ax_ser.set_ylabel("SER (log scale)")
    ax_ser.set_title("SER vs SNR")
    ax_ser.grid(True, ls=":")
    ax_ser.legend()

    plt.tight_layout()
    plt.show()


# ===============================================================
#              MAIN EXPERIMENT
# ===============================================================

if __name__ == "__main__":
    rng = np.random.default_rng(99)

    Ms = [4, 8, 16]     #Others
    # Ms = [4, 16]     #QAM            
    SNRdB_grid = np.arange(-2, 30.1, 2)

    tau_max = 0.1                   # small TO (fraction of symbol period)
    results_all = []
    A_list = [] 


    start_all = time.time()

    for M in Ms:
        print(f"\n=== {M}-PSK ===")
        # print(f"\n=== {M}-PAM ===")
        # print(f"\n=== {M}-QAM ===") 

        # constellation & bits

        A, bit_labels = make_mpsk_constellation(M) #For PSK
        # A, bit_labels = make_pam_constellation(M) #For PAM
        # A, bit_labels = make_qam_constellation(M)
        A_list.append(A)

        # FO limit = Δθ/2 = π/M
        phi_max = np.pi / M

        # sigma range for training (covers the SNR grid)
        Es = 1.0
        sigma_min = math.sqrt(Es / (10**(18/10))) * 0.9
        sigma_max = math.sqrt(Es / (10**(-2/10))) * 1.1
        sigma_range = (sigma_min, sigma_max)

        print("Training ML classifier...")
        scaler, clf = train_classifier(
            A, bit_labels,
            train_per_sym=30000,
            sigma_range=sigma_range,
            phi_max=phi_max,
            tau_max=tau_max,
            rng=rng
        )

        print("Evaluating MF vs ML...")
        res = evaluate(
            A, bit_labels, scaler, clf,
            SNRdB_grid,
            trials_per_point=3000,
            repeats=4,
            phi_max=phi_max,
            tau_max=tau_max,
            rng=rng
        )
        results_all.append(res)


    print(f"\nTotal time: {time.time() - start_all:.1f} s")

    # plot
    plot_constellations_and_SER(results_all, Ms, A_list)
