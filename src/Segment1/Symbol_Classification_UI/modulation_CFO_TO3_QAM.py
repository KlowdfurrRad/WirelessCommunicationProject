import numpy as np
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
import xgboost as xgb  # <-- New import
import time

class KBasisModulationDashboard:
    def __init__(self):
        # To minimize dash board updates
        self.last_update = time.time() - 1.0

        # System parameters
        self.Ts = 1.0   # Time span
        self.fs = 1000  # idk
        self.t = np.linspace(0, self.Ts, int(self.fs * self.Ts), endpoint=False)
        self.trials = 1000  # number of trials of symbol creation
        self.rng = np.random.default_rng(42)

        # Fixed constellation limits
        self.xlim = (-3, 3)
        self.ylim = (-3, 3)

        # Offsets / mismatches (controlled by sliders)
        self.tau_frac = 0.0   # timing offset as fraction of Ts
        self.eps = 0.0        # frequency offset (cycles per Ts)

        # Note to self : find out what this does
        self.rx_mix = 0.0     # non-orthogonal RX mixing alpha (0 = orthogonal)

        # Model placeholder
        self.xgb_model = None

        self.setup_default_system()
        self.train_xgb_model()  # <-- New: Train model before creating dashboard
        self.create_dashboard()

    def setup_default_system(self):
        # Change to I/Q (cos/sin) basis functions
        self.k_carrier = 4.0 # Use k=4 for the carrier
        self.basis_functions = [
            lambda t: np.sqrt(2) * np.cos(2 * np.pi * self.k_carrier * t / self.Ts), # I
            lambda t: np.sqrt(2) * np.sin(2 * np.pi * self.k_carrier * t / self.Ts), # Q
        ]
        self.K = len(self.basis_functions)
        # k_list is no longer needed as a list, k_carrier is used

        # Build RX orthonormal basis samples (U_rx), then optionally make them non-orthogonal via rx_mix
        self.rebuild_rx_basis()

        # Symbols (4-QAM-like corners)
        self.symbols = [
            {"bits": "000", "amplitudes": [1, 0]},
            {"bits": "001", "amplitudes": [0, 1]},
            {"bits": "011", "amplitudes": [0, -1]},
            {"bits": "010", "amplitudes": [1, 1]},
            {"bits": "100", "amplitudes": [-1, 1]},
            {"bits": "101", "amplitudes": [-1, 0]},
            {"bits": "111", "amplitudes": [1, -1]},
            {"bits": "110", "amplitudes": [-1, -1]},
        ]

        self.M = len(self.symbols)
        self.bit_labels = [s["bits"] for s in self.symbols]
        self.A = np.array([
            np.pad(s["amplitudes"], (0, max(0, self.K - len(s["amplitudes"]))))[:self.K]
            for s in self.symbols
        ])

        # Colors per symbol
        cmap = plt.cm.get_cmap("plasma", self.M)
        self.sym_colors = [cmap(i) for i in range(self.M)]

    def rebuild_rx_basis(self):
        # ... (This function is unchanged) ...
        """Rebuild RX basis self.U from ideal functions and then inject controlled non-orthogonality."""
        # Ideal (orthonormal) basis columns
        U = np.zeros((len(self.t), self.K))
        for k, func in enumerate(self.basis_functions):
            U[:, k] = func(self.t)

        # Inject non-orthogonality: mix a fraction 'rx_mix' of column 2 into column 1, then renormalize col1.
        # This makes <u1,u2> ≠ 0 while keeping u1 unit-norm; u2 remains as-is.
        a = float(np.clip(self.rx_mix, 0.0, 0.99))
        if self.K >= 2 and a > 0:
            u1 = U[:, 0].copy()
            u2 = U[:, 1].copy()
            u1m = u1 + a * u2
            # Renormalize u1m to unit energy
            dt = self.t[1] - self.t[0]
            e = np.trapz(u1m * u1m, dx=dt)
            if e > 0:
                u1m = u1m / np.sqrt(e)
            U[:, 0] = u1m
            # u2 left unchanged (still unit energy from construction); now <u1,u2> != 0
        
        self.U = U  # RX basis used for matched-filter detection and for plotting basis/waveforms

    def train_xgb_model(self):
        """
        NEW: Generate training data and train an XGBoost classifier.
        """
        print("Training XGBoost model, please wait...")
        n_trials_per_symbol = 1000
        n_total_train = self.M * n_trials_per_symbol
        
        X_train = np.zeros((n_total_train, self.K))
        y_train = np.zeros(n_total_train, dtype=int)
        
        # --- IMPORTANT ---
        # Save the current rx_mix (from slider init), set it to 0.0 for training,
        # then restore it. This ensures the model is trained on an ideal
        # receiver basis, and the `rx_mix` slider tests its robustness.
        original_rx_mix = self.rx_mix
        self.rx_mix = 0.0
        self.rebuild_rx_basis()
        
        # Training data parameters
        train_noise_std = 2.5
        train_tau_min, train_tau_max = -0.02, 0.02
        train_eps_min, train_eps_max = -0.1, 0.1
        
        idx = 0
        for i in range(self.M):  # For each symbol
            A_i = self.A[i]
            for _ in range(n_trials_per_symbol):
                # Generate random impairments for this training point
                train_tau = self.rng.uniform(train_tau_min, train_tau_max)
                train_eps = self.rng.uniform(train_eps_min, train_eps_max)
                
                # --- Use REFACTORED synthesize_symbol ---
                r_train = self.synthesize_symbol(A_i, train_noise_std, train_tau, train_eps)
                
                # Use ideal RX basis (set above) for detection
                a_hat_train = self.matched_filter_detection(r_train)
                
                X_train[idx, :] = a_hat_train
                y_train[idx] = i  # The true symbol index
                idx += 1
        
        # Restore the original rx_mix and rebuild the basis
        self.rx_mix = original_rx_mix
        self.rebuild_rx_basis()
        
        # Train the classifier
        self.xgb_model = xgb.XGBClassifier(
            objective='multi:softmax',
            num_class=self.M,
            use_label_encoder=False,
            eval_metric='mlogloss'
        )
        self.xgb_model.fit(X_train, y_train)
        print("Model training complete.")

    def create_dashboard(self):
        # ... (This function is unchanged) ...
        self.fig = plt.figure(figsize=(16, 9))
        self.fig.suptitle('K-Basis Modulation Dashboard (XGBoost Receiver)', fontsize=16, fontweight='bold', y=0.98)

        gs = GridSpec(
            nrows=2, ncols=3, figure=self.fig,
            width_ratios=[1.0, 1.2, 1.0],
            height_ratios=[1.0, 1.0],
            left=0.05, right=0.98, top=0.93, bottom=0.18,  # leave room for 3 sliders
            wspace=0.08, hspace=0.15
        )

        # Left column (two rows)
        self.ax_basis   = self.fig.add_subplot(gs[0, 0])
        self.ax_symbols = self.fig.add_subplot(gs[1, 0])

        # Middle: constellation (span both rows)
        self.ax_const = self.fig.add_subplot(gs[:, 1])

        # Right: Two confusion matrices (top/bottom)
        gs_right = GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[:, 2], hspace=0.35)
        self.ax_cm_xgb = self.fig.add_subplot(gs_right[0, 0])
        self.ax_cm_mf  = self.fig.add_subplot(gs_right[1, 0])

        # --- Sliders ---
        # 3 sliders on bottom: noise sigma, tau/Ts, eps
        self.noise_ax = plt.axes([0.12, 0.06, 0.22, 0.04])
        self.tau_ax   = plt.axes([0.42, 0.06, 0.22, 0.04])
        self.eps_ax   = plt.axes([0.72, 0.06, 0.22, 0.04])

        self.noise_slider = Slider(self.noise_ax, 'AWGN σ', 0.0, 5.0, valinit=0.1, valfmt='%.3f') # Range changed
        self.tau_slider   = Slider(self.tau_ax,   'TO', -0.060, 0.060, valinit=0.0,   valfmt='%+.3f')
        self.eps_slider   = Slider(self.eps_ax,   'FO', -0.50, 0.50, valinit=0.0, valfmt='%+.3f')

        # Optional RX non-orthogonality (alpha) slider just above others
        self.rxmix_ax = plt.axes([0.12, 0.11, 0.22, 0.03])
        self.rxmix_slider = Slider(self.rxmix_ax, 'RX mix α', 0.0, 0.9, valinit=0.0, valfmt='%.2f')

        # Callbacks
        self.noise_slider.on_changed(self.update_dashboard)
        self.tau_slider.on_changed(self.on_sync_change)
        self.eps_slider.on_changed(self.on_sync_change)
        self.rxmix_slider.on_changed(self.on_rxmix_change)

        # Static plots setup
        self.plot_basis_functions()
        self.plot_symbol_waveforms()
        self.setup_constellation_axes()
        # self.setup_confusion_axes() # No longer needed, axes are created above

        # Initial run
        self.update_dashboard(self.noise_slider.val)

    # ---------- Sliders callbacks ----------
    def on_sync_change(self, _val):
        # ... (This function is unchanged) ...
        self.tau_frac = float(self.tau_slider.val)
        self.eps      = float(self.eps_slider.val)
        self.update_dashboard(self.noise_slider.val)

    def on_rxmix_change(self, _val):
        # ... (This function is unchanged) ...
        self.rx_mix = float(self.rxmix_slider.val)
        self.rebuild_rx_basis()
        # Repaint left plots (basis and nominal symbol waveforms) since U changed
        self.plot_basis_functions()
        self.plot_symbol_waveforms()
        self.update_dashboard(self.noise_slider.val)

    # ---------- Axes setup ----------
    def setup_constellation_axes(self):
        # ... (This function is unchanged) ...
        ax = self.ax_const
        ax.clear()
        ax.set_autoscale_on(False)
        ax.set_xlabel('φ₀ Amplitude', fontsize=12)
        ax.set_ylabel('φ₁ Amplitude', fontsize=12)
        ax.set_title('Rx Constellation', fontsize=14)
        ax.grid(True, alpha=0.3)
        ax.set_aspect('equal', adjustable='box')
        ax.set_xlim(*self.xlim)
        ax.set_ylim(*self.ylim)

        self.ber_text = ax.text(
            0.02, 0.98, '', transform=ax.transAxes,
            va='top', fontsize=11, fontweight='bold',
            bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.8)
        )

    def setup_confusion_axes(self):
        # This function is no longer used, plotting is handled
        # by the new plot_confusion_matrix helper
        pass

    # ---------- Plots (left column) ----------
    def plot_basis_functions(self):
        # ... (This function is unchanged) ...
        self.ax_basis.clear()
        cols = ['red', 'blue', 'green', 'orange', 'purple']
        for k in range(self.K):
            self.ax_basis.plot(self.t, self.U[:, k], label=f'φ_{k}(t)',
                                color=cols[k % len(cols)], linewidth=2)
        self.ax_basis.set_xlabel('Time (s)', fontsize=10)
        self.ax_basis.set_ylabel('Amplitude', fontsize=10)
        self.ax_basis.set_title('RX Basis Functions (φ)', fontsize=12)
        self.ax_basis.legend(fontsize=9)
        self.ax_basis.grid(True, alpha=0.3)
        self.ax_basis.tick_params(labelsize=9)

    def plot_symbol_waveforms(self):
        # ... (This function is unchanged) ...
        self.ax_symbols.clear()
        # Nominal (RX template) symbol waveforms
        for i in range(self.M):
            self.ax_symbols.plot(self.t, self.U @ self.A[i],
                                 label=f'{self.bit_labels[i]}',
                                 color=self.sym_colors[i], linewidth=1.5)
        self.ax_symbols.set_xlabel('Time (s)', fontsize=10)
        self.ax_symbols.set_ylabel('Amplitude', fontsize=10)
        #self.ax_symbols.set_title('Nominal Symbol Waveforms (using RX basis)', fontsize=12)
        self.ax_symbols.legend(fontsize=8, ncol=2)
        self.ax_symbols.grid(True, alpha=0.3)
        self.ax_symbols.tick_params(labelsize=9)

    # ---------- TX/RX chain ----------
    
    # --- REFACTORED FUNCTION ---
    def synthesize_symbol(self, amplitudes, noise_std=0.0, tau_frac=0.0, eps=0.0):
        """
        Build the TX waveform using specified timing offset (tau_frac) and CFO (eps).
        RX still correlates with the current RX basis self.U.
        
        MODIFIED to use I/Q (cos/sin) basis.
        """
        # Build TX basis with offsets
        t_tx = self.t - tau_frac * self.Ts  # Use argument tau_frac
        
        # Create the I (cos) and Q (sin) TX basis functions with offsets
        phi_I_tx = np.sqrt(2.0) * np.cos(2*np.pi*(self.k_carrier + eps) * (t_tx / self.Ts))
        phi_Q_tx = np.sqrt(2.0) * np.sin(2*np.pi*(self.k_carrier + eps) * (t_tx / self.Ts))

        # Build the signal s(t) = A_I * phi_I_tx(t) + A_Q * phi_Q_tx(t)
        s = amplitudes[0] * phi_I_tx + amplitudes[1] * phi_Q_tx

        if noise_std > 0:
            s = s + self.rng.normal(0.0, noise_std, size=s.shape)
        return s

    def matched_filter_detection(self, r):
        # ... (This function is unchanged) ...
        dt = self.t[1] - self.t[0]
        coeffs = np.zeros(self.K)
        for k in range(self.K):
            coeffs[k] = np.trapz(r * self.U[:, k], dx=dt)
        return coeffs

    def nearest_symbol(self, a_hat):
        # ... (This function is unchanged, but no longer the default) ...
        return int(np.argmin(np.sum((self.A - a_hat) ** 2, axis=1)))

    def compute_ber(self, true_bits, pred_bits):
        # ... (This function is unchanged) ...
        total = 0
        err = 0
        for tb, pb in zip(true_bits, pred_bits):
            n = min(len(tb), len(pb))
            total += n
            err += sum(tb[i] != pb[i] for i in range(n))
        return err / total if total else 0.0

    # ---------- Simulation & updates ----------
    def update_dashboard(self, noise_std):
        current_time = time.time()
        if current_time - self.last_update < 0.1:
            return  # Skip update if less than 0.1 seconds since last update
        self.last_update = current_time

        if self.xgb_model is None:
            print("Model not trained yet!")
            return
            
        true_idx = self.rng.integers(0, self.M, self.trials)
        recv_coeffs = np.zeros((self.trials, self.K))
        
        # Create arrays for both predictors
        pred_idx_xgb = np.zeros(self.trials, dtype=int)
        pred_idx_mf  = np.zeros(self.trials, dtype=int)
        correct_xgb = np.zeros(self.trials, dtype=bool)
        correct_mf  = np.zeros(self.trials, dtype=bool)

        for i in range(self.trials):
            # --- MODIFIED Call ---
            # Use slider values (self.tau_frac, self.eps) for live simulation
            r = self.synthesize_symbol(self.A[true_idx[i]], noise_std, self.tau_frac, self.eps)
            
            # Matched filter detection is affected by self.U (which self.rx_mix controls)
            a_hat = self.matched_filter_detection(r)
            recv_coeffs[i] = a_hat
            
            # --- *** KEY CHANGE: Get predictions from BOTH models *** ---
            pred_idx_xgb[i] = self.xgb_model.predict(a_hat.reshape(1, -1))[0] # <-- XGB way
            pred_idx_mf[i]  = self.nearest_symbol(a_hat)                      # <-- MF way
            
            correct_xgb[i] = (pred_idx_xgb[i] == true_idx[i])
            correct_mf[i]  = (pred_idx_mf[i] == true_idx[i])

        # Calculate stats for both
        ber_xgb = self.compute_ber([self.bit_labels[i] for i in true_idx],
                                   [self.bit_labels[i] for i in pred_idx_xgb])
        ber_mf  = self.compute_ber([self.bit_labels[i] for i in true_idx],
                                   [self.bit_labels[i] for i in pred_idx_mf])

        CM_xgb = np.zeros((self.M, self.M), dtype=int)
        CM_mf  = np.zeros((self.M, self.M), dtype=int)
        for t, p_xgb, p_mf in zip(true_idx, pred_idx_xgb, pred_idx_mf):
            CM_xgb[t, p_xgb] += 1
            CM_mf[t, p_mf]   += 1

        self.update_plots(recv_coeffs, correct_xgb, float(noise_std), ber_xgb, ber_mf, true_idx, CM_xgb, CM_mf)

    def update_plots(self, recv_coeffs, correct_xgb, noise_std, ber_xgb, ber_mf, true_idx, CM_xgb, CM_mf):
        # ---- Constellation (Shows XGBoost results) ----
        ax = self.ax_const
        ax.cla()
        ax.set_autoscale_on(False)
        ax.set_xlabel('φ₀ Amplitude', fontsize=12)
        ax.set_ylabel('φ₁ Amplitude', fontsize=12)
        ax.set_title('Rx Constellation (XGBoost Predictions)', fontsize=14) # Title updated
        ax.grid(True, alpha=0.3)
        ax.set_aspect('equal', adjustable='box')
        ax.set_xlim(*self.xlim)
        ax.set_ylim(*self.ylim)

        # Correct samples per symbol (colored)
        for s in range(self.M):
            idxs = np.where((true_idx == s) & (correct_xgb == True))[0] # Use correct_xgb
            if idxs.size:
                ax.scatter(recv_coeffs[idxs, 0], recv_coeffs[idxs, 1],
                           s=4, alpha=0.65, color=self.sym_colors[s], zorder=1)

        # Errors: big red dots (from XGBoost)
        err_mask = ~correct_xgb # Use correct_xgb
        if np.any(err_mask):
            ax.scatter(recv_coeffs[err_mask, 0], recv_coeffs[err_mask, 1],
                       s=14, alpha=0.9, color='red', zorder=2)

        # Ideal (target) constellation + labels
        ax.scatter(self.A[:, 0], self.A[:, 1],
                   marker='o', s=360, facecolors='none',
                   edgecolors='black', linewidth=1.0, zorder=10)
        for i, (x, y) in enumerate(self.A[:, :2]):
            ax.annotate(self.bit_labels[i], (x, y), xytext=(14, 14), textcoords='offset points',
                        fontsize=11, fontweight='bold', ha='center', va='center',
                        bbox=dict(boxstyle='round,pad=0.25', facecolor='white', alpha=0.85), zorder=11)

        # BER / offsets box
        self.ber_text = ax.text(
            0.02, 0.98,
            f'Trials: {self.trials:,}\n'
            f'BER (XGB): {ber_xgb:.6f}\n'
            f'BER (MF): {ber_mf:.6f}\n'
            f'σ: {noise_std:.3f}\n'
            f'τ/Ts: {self.tau_frac:+.3f}\n'
            f'ε: {self.eps:+.3f}\n'
            f'α: {self.rx_mix:.2f}',
            transform=ax.transAxes, va='top', fontsize=11, fontweight='bold',
            bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.8)
        )

        # ---- Confusion Matrices ----
        self.plot_confusion_matrix(self.ax_cm_xgb, CM_xgb, "Confusion Matrix (XGBoost)")
        self.plot_confusion_matrix(self.ax_cm_mf, CM_mf, "Confusion Matrix (Matched Filter)")

        self.fig.canvas.draw_idle()

    def plot_confusion_matrix(self, ax, CM, title):
        """
        NEW: Helper function to draw a confusion matrix on a specific axis.
        """
        ax.cla()
        ax.set_aspect('equal', adjustable='box')

        # Emphasize off-diagonal by scaling vmax to off-diag max (keeps diagonal visible with tint)
        CM_display = CM.copy().astype(float)
        np.fill_diagonal(CM_display, 0.0)
        off_diag_max = np.nanmax(CM_display)
        vmax = max(1, off_diag_max) if not np.isnan(off_diag_max) else 1

        im = ax.imshow(CM, cmap="Greys", vmin=0, vmax=vmax, aspect='equal')

        # Light highlight on diagonal cells
        for i in range(self.M):
            rect = plt.Rectangle((i - 0.5, i - 0.5), 1, 1, facecolor='yellow', alpha=0.25)
            ax.add_patch(rect)

        ax.set_title(title, fontsize=14)
        ax.set_xticks(np.arange(self.M))
        ax.set_xticklabels(self.bit_labels, rotation=45, ha="right", fontsize=9)
        ax.set_yticks(np.arange(self.M))
        ax.set_yticklabels(self.bit_labels, fontsize=9)

        for i in range(self.M):
            for j in range(self.M):
                # Invert colors for better contrast on 'Greys' cmap
                text_color = 'white' if CM[i,j] > vmax * 0.5 else 'black'
                if i == j:
                    text_color = 'blue'
                if i != j and CM[i,j] > 0:
                    text_color = 'red'

                ax.text(j, i, str(CM[i, j]), ha="center", va="center",
                         fontsize=9, color=text_color, weight='bold' if i != j else 'normal')

    def show(self):
        plt.show()


if __name__ == "__main__":
    dashboard = KBasisModulationDashboard()
    dashboard.show()