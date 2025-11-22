import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from scipy.signal import upfirdn
import matplotlib.pyplot as plt
from tqdm import tqdm

class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=3, padding=1, stride=stride)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm1d(out_channels)

        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=stride),
                nn.BatchNorm1d(out_channels)
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        identity = self.shortcut(x)
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out = out + identity
        out = self.relu(out)
        return out
    
class IQResNet(nn.Module):
    def __init__(self, input_length):
        super().__init__()
        self.conv = nn.Conv1d(2, 16, kernel_size=3, padding=1)
        self.res1 = ResidualBlock(16, 16, stride=1)
        self.res2 = ResidualBlock(16, 32, stride=2)   
        self.res3 = ResidualBlock(32, 64, stride=2)   

        L2 = input_length // 2
        L4 = L2 // 2
        self.fc = nn.Linear(64 * L4, 1)

    def forward(self, x):
        x = self.conv(x)
        x = self.res1(x)
        x = self.res2(x)
        x = self.res3(x)
        x = x.flatten(1)
        x = self.fc(x)
        return x.squeeze(-1)
    
def rrc_filter(beta, sps, N=6):
    T = 1.0
    t = np.arange(-N*T/2, N*T/2 + 1/sps, 1/sps)
    eps = 1e-10
    num = np.sin(np.pi * t * (1 - beta) / T) + 4 * beta * t / T * np.cos(np.pi * t * (1 + beta) / T)
    den = np.pi * t * (1 - (4*beta*t/T)**2) + eps
    h = num / den
    h = h / np.sqrt(np.sum(h*h))
    return h

def mod_bpsk(bits):
    return 2*bits - 1

def mod_2fsk(bits, h=1.0):
    delta = (bits*2 - 1) * (0.5) 
    phase = np.cumsum(2*np.pi*delta)
    return np.exp(1j*phase)

def mod_4pam(symbols):
    map4 = np.array([-3, -1, 1, 3])
    return map4[symbols]

def mod_16qam(symbols):
    I = (symbols // 4) * 2 - 3
    Q = (symbols % 4) * 2 - 3
    return I + 1j*Q

def mod_4qam(symbols):
    I = (symbols // 2) * 2 - 1
    Q = (symbols % 2) * 2 - 1
    return I + 1j*Q

def generate_sample(L=1024, R=8, modulation="BPSK", channel="AWGN"):
    beta = np.random.uniform(0.2, 0.7)          
    delta_f = np.random.uniform(-0.2, 0.2)      
    SNR_dB = np.random.choice(np.arange(-20, 32, 2))

    symb_count = max(1, L // R)

    if modulation == "BPSK":
        bits = np.random.randint(0, 2, symb_count)
        symbols = mod_bpsk(bits)
    elif modulation == "2FSK":
        bits = np.random.randint(0, 2, symb_count)
        symbols = mod_2fsk(bits)
    elif modulation == "16QAM":
        syms = np.random.randint(0, 16, symb_count)
        symbols = mod_16qam(syms)
    elif modulation == "4PAM":
        syms = np.random.randint(0, 4, symb_count)
        symbols = mod_4pam(syms)
    elif modulation == "4QAM":
        syms = np.random.randint(0, 4, symb_count)
        symbols = mod_4qam(syms)
    else:
        raise ValueError("Unknown modulation: "+modulation)

    h = rrc_filter(beta, sps=R)
    tx = upfirdn(h, symbols, up=R)    

    if len(tx) < L:
        tx = np.pad(tx, (0, L - len(tx)))
    else:
        tx = tx[:L]

    if channel == "Rayleigh":
        h_ray = (np.random.randn() + 1j*np.random.randn())/np.sqrt(2)
        tx = tx * h_ray

    theta = np.random.uniform(0, 2*np.pi)
    n = np.arange(L)
    rx = tx * np.exp(1j*(2*np.pi*delta_f*n + theta))

    sig_pow = np.mean(np.abs(rx)**2)
    noise_pow = sig_pow / (10**(SNR_dB/10))
    noise = np.sqrt(noise_pow/2)*(np.random.randn(L) + 1j*np.random.randn(L))
    rx = rx + noise

    I = np.real(rx)
    Q = np.imag(rx)
    iq = np.vstack([I, Q]).astype(np.float32)
    return torch.tensor(iq), torch.tensor(delta_f, dtype=torch.float32)

class CFO_Dataset(Dataset):
    def __init__(self, L=1024, R=8, mod_list=None, channel="AWGN", N=100000):
        self.L = L
        self.R = R
        self.channel = channel
        self.N = N
        self.mod_list = mod_list if mod_list else ["BPSK"]

    def __len__(self):
        return self.N

    def __getitem__(self, idx):
        mod = np.random.choice(self.mod_list)
        iq, cfo = generate_sample(L=self.L, R=self.R, modulation=mod, channel=self.channel)
        return iq, cfo

def train_model(model, train_loader, device, epochs=20, lr0=0.02):
    model.to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr0)
    lr_schedule = {5: 0.1, 10: 0.1}

    for epoch in range(epochs):
        if epoch in lr_schedule:
            for g in optimizer.param_groups:
                g['lr'] *= lr_schedule[epoch]
            print(f"Epoch {epoch}: LR adjusted to {optimizer.param_groups[0]['lr']:.6f}")

        model.train()
        total_loss = 0.0
        total_samples = 0
        pbar = tqdm(train_loader, desc=f"Train Epoch {epoch+1}/{epochs}")
        for iq_batch, cfo_batch in pbar:
            iq_batch = iq_batch.to(device)  
            cfo_batch = cfo_batch.to(device)

            optimizer.zero_grad()
            preds = model(iq_batch)
            loss = criterion(preds, cfo_batch)
            loss.backward()
            optimizer.step()

            bs = iq_batch.shape[0]
            total_loss += loss.item() * bs
            total_samples += bs
            pbar.set_postfix({"batch_loss": loss.item()})

        epoch_mse = total_loss / total_samples
        print(f"Epoch {epoch+1} completed. Training MSE: {epoch_mse:.6e}")

def generate_sample_fixed_SNR(L=1024, R=8, modulation="BPSK", channel="AWGN", SNR_dB=0):
    iq, cfo = generate_sample(L=L, R=R, modulation=modulation, channel=channel)
    rx = iq[0].numpy() + 1j * iq[1].numpy()

    sig_pow = np.mean(np.abs(rx)**2)
    noise_pow = sig_pow / (10**(SNR_dB/10))
    noise = np.sqrt(noise_pow/2)*(np.random.randn(len(rx)) + 1j*np.random.randn(len(rx)))
    rx = rx + noise

    I = np.real(rx)
    Q = np.imag(rx)
    return torch.tensor(np.vstack([I, Q]), dtype=torch.float32), cfo

@torch.no_grad()
def evaluate_MSE(model, SNR_dB, modulation, N=2000, L=1024, R=8, channel="AWGN", device='cpu'):
    model.eval()
    mse_sum = 0.0
    for _ in range(N):
        iq, cfo = generate_sample_fixed_SNR(L=L, R=R, modulation=modulation, channel=channel, SNR_dB=SNR_dB)
        iq = iq.unsqueeze(0).to(device)
        cfo = cfo.to(device)
        pred = model(iq)
        mse_sum += (pred - cfo).pow(2).item()
    return mse_sum / N

def evaluate_over_SNR(model, mod_list, L=1024, R=8, channel="AWGN", SNR_range=np.arange(-20,32,2), N=2000, device='cpu'):
    results = {}
    for mod in mod_list:
        print(f"Evaluating modulation: {mod}")
        mse_list = []
        for snr in SNR_range:
            print(f" SNR={snr} dB ...", end='')
            m = evaluate_MSE(model, snr, modulation=mod, N=N, L=L, R=R, channel=channel, device=device)
            mse_list.append(m)
            print(f" MSE={m:.3e}")
        results[mod] = np.array(mse_list)
    return SNR_range, results

def kay_estimator(x):
    prod = x[1:] * np.conj(x[:-1])
    angs = np.angle(prod)
    mean_ang = np.mean(angs)
    fhat = mean_ang / (2*np.pi)
    if fhat > 0.5:
        fhat -= 1.0
    if fhat < -0.5:
        fhat += 1.0
    return fhat

def kay_estimator_batch(iq_tensor):
    rx = iq_tensor[0].numpy() + 1j*iq_tensor[1].numpy()
    return kay_estimator(rx)

def kay2_estimator_batch(iq_tensor):
    rx = iq_tensor[0].numpy() + 1j*iq_tensor[1].numpy()
    rx2 = rx**2
    f2 = kay_estimator(rx2)
    return f2 / 2.0

@torch.no_grad()
def evaluate_kay_baselines(SNR_range, modulation, N=2000, L=1024, R=8, channel="AWGN"):
    kay_mse = []
    kay2_mse = []
    for snr in SNR_range:
        mse_k = 0.0
        mse_k2 = 0.0
        for _ in range(N):
            iq, cfo = generate_sample_fixed_SNR(L=L, R=R, modulation=modulation, channel=channel, SNR_dB=snr)
            true = cfo.item()
            est_k = kay_estimator_batch(iq)
            mse_k += (est_k - true)**2
            est_k2 = kay2_estimator_batch(iq)
            mse_k2 += (est_k2 - true)**2
        kay_mse.append(mse_k / N)
        kay2_mse.append(mse_k2 / N)
    return np.array(kay_mse), np.array(kay2_mse)

def plot_mse_vs_snr(SNR_range, results_dict, title, savepath=None):
    plt.figure(figsize=(8,5))
    for label, mse in results_dict.items():
        mse = np.array(mse) + 1e-20
        plt.plot(SNR_range, np.log10(mse), label=label)
    plt.xlabel("SNR (dB)")
    plt.ylabel("log10(MSE)")
    plt.title(title)
    plt.grid(True)
    plt.legend()
    if savepath:
        plt.savefig(savepath, dpi=200)
    plt.show()


if __name__ == "__main__":
    L = 1024
    R = 8
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_dataset = CFO_Dataset(
        L=1024,
        R=8,
        mod_list=["BPSK","2FSK","16QAM","4PAM"],
        channel="Rayleigh",
        N=312000
    )

    test_dataset = CFO_Dataset(
        L=1024,
        R=8,
        mod_list=["BPSK","2FSK","16QAM","4PAM"],
        channel="Rayleigh",
        N=156000    
    )
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True, num_workers=2, pin_memory=True)

    model = IQResNet(input_length=L)
    print("Model params:", sum(p.numel() for p in model.parameters()))
    train_model(model, train_loader, device=device, epochs=20, lr0=0.02)

    SNR_range = np.arange(-20, 32, 4)   
    mod_to_eval = ["BPSK", "2FSK", "16QAM", "4PAM"]

    srange, res = evaluate_over_SNR(model, mod_to_eval, L=L, R=R, channel="AWGN", SNR_range=SNR_range, N=200, device=device)
    kay_mse_16QAM, kay2_mse_16QAM = evaluate_kay_baselines(SNR_range, modulation="16QAM", N=200, L=L, R=R, channel="AWGN")
    # kay_mse_4QAM, kay2_mse_4QAM = evaluate_kay_baselines(SNR_range, modulation="4QAM", N=200, L=L, R=R, channel="AWGN")
    kay_mse_4PAM, kay2_mse_4PAM = evaluate_kay_baselines(SNR_range, modulation="4PAM", N=200, L=L, R=R, channel="AWGN")
    kay_mse_BPSK, kay2_mse_BPSK = evaluate_kay_baselines(SNR_range, modulation="BPSK", N=200, L=L, R=R, channel="AWGN")
    kay_mse_2FSK, kay2_mse_2FSK = evaluate_kay_baselines(SNR_range, modulation="2FSK", N=200, L=L, R=R, channel="AWGN")

    plot_dict = {}
    for m in mod_to_eval:
        plot_dict[f"IQ-ResNet ({m})"] = res[m]
    plot_dict["Kay (16QAM)"] = kay_mse_16QAM
    # plot_dict["Kay2 (16QAM)"] = kay2_mse_16QAM
    # plot_dict["Kay (4QAM)"] = kay_mse_4QAM
    # plot_dict["Kay2 (4QAM)"] = kay2_mse_4QAM
    plot_dict["Kay (BPSK)"] = kay_mse_BPSK
    # plot_dict["Kay2 (BPSK)"] = kay2_mse_BPSK
    plot_dict["Kay (2FSK)"] = kay_mse_2FSK
    # plot_dict["Kay2 (2FSK)"] = kay2_mse_2FSK
    plot_dict["Kay (4PAM)"] = kay_mse_4PAM



    plot_mse_vs_snr(SNR_range, plot_dict, "MSE vs SNR (log10 MSE)")

    torch.save(model.state_dict(), "iq_resnet_demo.pth")
    print("Saved model -> iq_resnet_demo.pth")
