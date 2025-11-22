import numpy as np
import matplotlib.pyplot as plt
import xgboost as xgb
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay
import os
import pandas as pd
from datetime import datetime
from scipy import stats  # Required for calculating the mode

class ModulationDataGenerator:
    def __init__(self, waveform_length=100):
        self.Ts = 1.0
        self.fs = waveform_length / self.Ts
        self.t = np.linspace(0, self.Ts, int(waveform_length), endpoint=False)
        self.k_carrier = 4.0
        self.rng = np.random.default_rng(42)

    def synthesize_symbol(self, amplitudes, noise_std=0.0, tau_frac=0.0, eps=0.0):
        t_tx = self.t - tau_frac * self.Ts 
        phase_arg = 2 * np.pi * (self.k_carrier + eps) * (t_tx / self.Ts)

        phi_I_tx = np.sqrt(2.0) * np.cos(phase_arg)
        phi_Q_tx = np.sqrt(2.0) * np.sin(phase_arg)

        s = amplitudes[0] * phi_I_tx + amplitudes[1] * phi_Q_tx

        if noise_std > 0:
            s = s + self.rng.normal(0.0, noise_std, size=s.shape)
        return s

    def generate_dataset(self, n_symbols_per_scheme, snr_db=10, freq_offset_bound=0.0, time_offset_bound=0.0):
        data = []
        labels = []
        label_map = {0: 'BPSK', 1: '4QAM', 2: '16QAM', 3: '64QAM', 4: '2FSK', 5: '4PAM'}
        
        noise_power = 1.0 / (10 ** (snr_db / 10.0))
        noise_std = np.sqrt(noise_power)

        # print(f"Generating {n_symbols_per_scheme} symbols per scheme...")

        for label_idx, scheme in label_map.items():
            # Define Constellations (Unit Energy)
            if scheme == 'BPSK':
                pts = np.array([[-1, 0], [1, 0]])
                norm = np.sqrt(1)
            elif scheme == '4QAM':
                pts = np.array([[i, j] for i in [-1, 1] for j in [-1, 1]])
                norm = np.sqrt(2)
            elif scheme == '16QAM':
                vals = [-3, -1, 1, 3]
                pts = np.array([[i, j] for i in vals for j in vals])
                norm = np.sqrt(10)
            elif scheme == '64QAM':
                vals = [-7, -5, -3, -1, 1, 3, 5, 7]
                pts = np.array([[i, j] for i in vals for j in vals])
                norm = np.sqrt(42)
            elif scheme == '4PAM':
                vals = [-3, -1, 1, 3]
                pts = np.array([[i, 0] for i in vals])
                norm = np.sqrt(5)
            elif scheme == '2FSK':
                pts = np.array([[1, 0], [1, 0]])
                norm = 1.0
                f_dev = 1.5 
                fsk_shifts = [-f_dev, f_dev]

            pts_normalized = pts / norm
            random_indices = self.rng.integers(0, len(pts_normalized), n_symbols_per_scheme)

            for idx in random_indices:
                amps = pts_normalized[idx]
                
                rand_tau = self.rng.uniform(-time_offset_bound, time_offset_bound)
                rand_eps = self.rng.uniform(-freq_offset_bound, freq_offset_bound)
                
                if scheme == '2FSK':
                    rand_eps += fsk_shifts[idx]

                waveform = self.synthesize_symbol(amps, noise_std, rand_tau, rand_eps)
                data.append(waveform)
                labels.append(label_idx)

        return np.array(data), np.array(labels), label_map

class ModulationClassifier:
    def __init__(self):
        self.model = None

    def train_and_evaluate(self, X, y, label_map, save_path, snr, fo, to, block_size=10):
        """
        Custom split and evaluation.
        Train: Individual symbols.
        Test: Blocks of 10 symbols (same label), prediction based on Mode of 10 predictions.
        """
        
        # --- 1. Custom Train/Test Split preserving blocks ---
        unique_classes = np.unique(y)
        X_train_list, y_train_list = [], []
        X_test_blocks_list, y_test_blocks_list = [], []

        for cls in unique_classes:
            # Get all data for this class
            indices = np.where(y == cls)[0]
            X_cls = X[indices]
            
            # Split 50/50
            split_point = int(len(X_cls) * 0.5)
            
            # Training Data: Keep as individual symbols
            X_train_list.append(X_cls[:split_point])
            y_train_list.append(np.full(split_point, cls))
            
            # Testing Data: Group into blocks
            X_cls_test = X_cls[split_point:]
            
            # Truncate to ensure divisibility by block_size
            n_samples_test = len(X_cls_test)
            n_blocks = n_samples_test // block_size
            cutoff = n_blocks * block_size
            
            X_cls_test = X_cls_test[:cutoff]
            
            # Reshape into (N_blocks, block_size, features)
            # e.g., (100, 10, 100)
            X_blocks = X_cls_test.reshape(n_blocks, block_size, -1)
            
            X_test_blocks_list.append(X_blocks)
            y_test_blocks_list.append(np.full(n_blocks, cls)) # One label per block

        # Combine Training Data
        X_train = np.vstack(X_train_list)
        y_train = np.concatenate(y_train_list)

        # Combine Test Data
        # X_test_grouped shape: (Total_Blocks, block_size, waveform_len)
        X_test_grouped = np.vstack(X_test_blocks_list) 
        y_test_grouped = np.concatenate(y_test_blocks_list)

        # --- 2. Train XGBoost (on individual symbols) ---
        self.model = xgb.XGBClassifier(
            objective='multi:softmax', num_class=len(label_map),
            n_estimators=200, learning_rate=0.1, max_depth=3,
            eval_metric='mlogloss', use_label_encoder=False
        )
        self.model.fit(X_train, y_train)
        
        # Calculate Train Accuracy (on individual symbols)
        train_preds_raw = self.model.predict(X_train)
        acc_train = accuracy_score(y_train, train_preds_raw)
        
        # --- 3. Evaluate Test Data (Block Voting) ---
        
        # We need to predict on the individual symbols inside the blocks first.
        # Flatten: (Total_Blocks * 10, waveform_len)
        n_test_blocks, b_size, n_feats = X_test_grouped.shape
        X_test_flat = X_test_grouped.reshape(n_test_blocks * b_size, n_feats)
        
        # Get raw predictions for every symbol in the test set
        raw_test_preds = self.model.predict(X_test_flat)
        
        # Reshape back to blocks: (Total_Blocks, 10)
        preds_grouped = raw_test_preds.reshape(n_test_blocks, b_size)
        
        # --- MAJORITY VOTE ---
        # scipy.stats.mode returns mode and count. We take mode [0].
        # axis=1 calculates mode across the 10 symbols in the block
        final_block_preds = stats.mode(preds_grouped, axis=1, keepdims=False)[0]
        
        # Calculate Test Accuracy (Block level)
        acc_test = accuracy_score(y_test_grouped, final_block_preds)
        
        print(f"   -> Training Acc (Symbol): {acc_train:.4f} | Testing Acc (Block Vote): {acc_test:.4f}")
        
        # Plot CM using the Block Predictions
        self.plot_confusion_matrices(y_train, train_preds_raw, 
                                     y_test_grouped, final_block_preds, 
                                     label_map, save_path, snr, fo, to, acc_test)
        
        return acc_train, acc_test

    def plot_confusion_matrices(self, y_train, p_train, y_test, p_test, label_map, save_path, snr, fo, to, test_acc):
        fig, axs = plt.subplots(1, 2, figsize=(12, 5))
        class_names = [label_map[i] for i in range(len(label_map))]
        
        # Training CM (Symbol Level)
        ConfusionMatrixDisplay.from_predictions(y_train, p_train, display_labels=class_names, 
                                                ax=axs[0], cmap='Blues', colorbar=False)
        axs[0].set_title(f"Training CM (Symbol-wise)\n(SNR={snr}dB, FO={fo}, TO={to})")
        
        # Testing CM (Block Level)
        ConfusionMatrixDisplay.from_predictions(y_test, p_test, display_labels=class_names, 
                                                ax=axs[1], cmap='Greens', colorbar=False)
        axs[1].set_title(f"Testing CM (Block Vote, Acc={test_acc:.2%})\n(SNR={snr}dB, FO={fo}, TO={to})")
        
        plt.tight_layout()
        plt.savefig(save_path)
        plt.close(fig) 

# --- PLOTTING FUNCTION ---
def plot_received_constellations(X, y, label_map, save_path, snr, fo, to, waveform_len=100):
    """
    Performs Matched Filtering and plots constellations.
    Note: Plots individual symbols to show distribution, not blocks.
    """
    # 1. Create Ideal Receiver Basis (No offsets)
    Ts = 1.0
    t = np.linspace(0, Ts, waveform_len, endpoint=False)
    k = 4.0
    dt = t[1] - t[0]
    
    # Ideal basis functions
    ref_I = np.sqrt(2.0) * np.cos(2 * np.pi * k * t / Ts)
    ref_Q = np.sqrt(2.0) * np.sin(2 * np.pi * k * t / Ts)
    
    # 2. Matched Filter Projection
    I_rx = np.dot(X, ref_I) * dt
    Q_rx = np.dot(X, ref_Q) * dt
    
    # 3. Plotting
    schemes_to_plot = [lbl for idx, lbl in label_map.items() if lbl != '2FSK']
    n_plots = len(schemes_to_plot)
    
    fig, axs = plt.subplots(1, n_plots, figsize=(3 * n_plots, 4), constrained_layout=True)
    fig.suptitle(f"Received Constellations (SNR={snr}dB, FO={fo}, TO={to})", fontsize=14)
    
    plot_idx = 0
    for label_idx, name in label_map.items():
        if name == '2FSK':
            continue
            
        # Extract points belonging to this class
        mask = (y == label_idx)
        i_pts = I_rx[mask]
        q_pts = Q_rx[mask]

        # --- FIX START: Handle empty class and downsampling ---
        if len(i_pts) == 0:
            # If no data for this class, skip or just move to next plot
            plot_idx += 1
            continue
            
        # Downsample for visuals (take first 500 points)
        # This keeps the plot clean without crashing on missing data
        i_pts = i_pts[:500]
        q_pts = q_pts[:500]
        # --- FIX END ---
        
        # Plot
        ax = axs[plot_idx] if n_plots > 1 else axs
        ax.scatter(i_pts, q_pts, s=3, alpha=0.4, c='blue')
        
        ax.set_title(name)
        ax.set_xlabel("In-Phase (I)")
        ax.set_aspect('equal', 'box')
        ax.grid(True, alpha=0.3)
        
        # Set limits centered on origin
        limit = np.max(np.abs(np.concatenate([i_pts, q_pts]))) * 1.1
        ax.set_xlim(-limit, limit)
        ax.set_ylim(-limit, limit)
        
        if plot_idx == 0:
            ax.set_ylabel("Quadrature (Q)")
            
        plot_idx += 1
        
    plt.savefig(save_path)
    plt.close(fig)

if __name__ == "__main__":
    WAVEFORM_LEN = 100
    # Generating 2000 symbols per scheme.
    # Split 50/50 = 1000 Train (symbols), 1000 Test (symbols).
    # 1000 Test symbols / 10 block size = 100 Test Blocks (runs) per scheme.
    N_SYMBOLS = 2000 
    BLOCK_SIZE = 10
    
    # Simulation parameters (Lists)
    USER_SNR_DB_LIST = [3, 5, 15]
    FREQ_OFFSET_BOUND_LIST = [0.0, 0.02, 0.05, 0.15]
    TIME_OFFSET_BOUND_LIST = [0.0, 0.01, 0.03, 0.05]

    # --- DIRECTORY SETUP ---
    timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    parent_dir = f"./run_{timestamp_str}"
    
    const_dir = os.path.join(parent_dir, "constellations")
    cm_dir = os.path.join(parent_dir, "confusion_matrices")
    
    os.makedirs(const_dir, exist_ok=True)
    os.makedirs(cm_dir, exist_ok=True)
    
    csv_path = os.path.join(parent_dir, "model_accuracy_log.csv")
    
    print(f"Output directory created: {parent_dir}")
    
    gen = ModulationDataGenerator(waveform_length=WAVEFORM_LEN)
    classifier = ModulationClassifier()

    total_iterations = len(USER_SNR_DB_LIST) * len(FREQ_OFFSET_BOUND_LIST) * len(TIME_OFFSET_BOUND_LIST)
    curr_iter = 0

    print(f"Starting batch processing of {total_iterations} scenarios...")

    for snr in USER_SNR_DB_LIST:
        for fo in FREQ_OFFSET_BOUND_LIST:
            for to in TIME_OFFSET_BOUND_LIST:
                curr_iter += 1
                print(f"[{curr_iter}/{total_iterations}] Processing: SNR={snr}dB, FO={fo}, TO={to}...")
                
                # Filenames
                file_suffix = f"SNR{snr}_FO{fo}_TO{to}.png"
                const_save_path = os.path.join(const_dir, f"constellation_{file_suffix}")
                cm_save_path = os.path.join(cm_dir, f"cm_{file_suffix}")

                # 1. Generate Data
                X, y, labels = gen.generate_dataset(N_SYMBOLS, snr, fo, to)
                
                # 2. Plot and Save Constellations 
                # FIX: Pass the FULL dataset (X, y) so all classes are present.
                # The function now internally slices the first 500 per class.
                plot_received_constellations(X, y, labels, save_path=const_save_path, 
                                             snr=snr, fo=fo, to=to, waveform_len=WAVEFORM_LEN)
                
                # 3. Train, Evaluate (Block Vote), Plot CM
                train_acc, test_acc = classifier.train_and_evaluate(X, y, labels, 
                                                                    save_path=cm_save_path,
                                                                    snr=snr, fo=fo, to=to,
                                                                    block_size=BLOCK_SIZE)
                
                # 4. Log to CSV
                log_data = {
                    'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    'snr_db': snr,
                    'freq_offset_bound': fo,
                    'time_offset_bound': to,
                    'n_symbols_total': N_SYMBOLS,
                    'block_size': BLOCK_SIZE,
                    'train_accuracy_symbol': train_acc,
                    'test_accuracy_block': test_acc,
                    'constellation_file': os.path.basename(const_save_path),
                    'cm_file': os.path.basename(cm_save_path)
                }
                
                df = pd.DataFrame([log_data])
                
                if not os.path.isfile(csv_path):
                    df.to_csv(csv_path, index=False)
                else:
                    df.to_csv(csv_path, mode='a', header=False, index=False)
        
    print(f"Batch processing complete. Results logged to {csv_path}")