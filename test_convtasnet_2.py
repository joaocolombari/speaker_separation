import torch
import torchaudio
import torchaudio.functional as F
import soundfile as sf
import numpy as np
import time
import pandas as pd

# =========================
# CONFIG
# =========================
AUDIO_FILE = "mixed_speech_2_sources.wav"

# =========================
# MÉTRICAS
# =========================
def compute_metrics(s1, s2):
    # 🔥 NORMALIZAÇÃO (ESSENCIAL)
    s1 = s1 / (np.max(np.abs(s1)) + 1e-9)
    s2 = s2 / (np.max(np.abs(s2)) + 1e-9)

    if np.dot(s1, s2) < 0:
        s2 = -s2

    corr = np.corrcoef(s1, s2)[0,1]
    leakage = np.sum((s1 * s2)**2)

    return corr, leakage


# =========================
# PREPROCESS
# =========================
def load_audio():
    data, sr = sf.read(AUDIO_FILE)

    if len(data.shape) > 1:
        data = data.mean(axis=1)

    waveform = torch.tensor(data).float().unsqueeze(0).unsqueeze(0)
    waveform = F.resample(waveform, sr, 8000)
    waveform = waveform / (waveform.abs().max() + 1e-9)

    return waveform


# =========================
# MODELO 1: ConvTasNet
# =========================
def run_convtasnet(waveform):
    bundle = torchaudio.pipelines.CONVTASNET_BASE_LIBRI2MIX
    model = bundle.get_model()
    model.eval()

    t0 = time.time()
    with torch.no_grad():
        out = model(waveform)
    t1 = time.time()

    s1 = out[0,0].detach().cpu().numpy()
    s2 = out[0,1].detach().cpu().numpy()

    return s1, s2, t1 - t0


# =========================
# MODELO 2: SepFormer
# =========================
def run_sepformer(waveform):
    from speechbrain.inference.separation import SepformerSeparation

    model = SepformerSeparation.from_hparams(
        source="speechbrain/sepformer-wsj02mix",
        savedir="pretrained_sepformer"
    )

    # SepFormer usa shape diferente
    waveform_sb = waveform.squeeze(1)

    t0 = time.time()
    with torch.no_grad():
        out = model.separate_batch(waveform_sb)
    t1 = time.time()

    out = out.permute(0,2,1)

    s1 = out[0,0].detach().cpu().numpy()
    s2 = out[0,1].detach().cpu().numpy()

    return s1, s2, t1 - t0

def run_dprnn(waveform):
    from asteroid.models import DPRNNTasNet
    import numpy as np
    import torch

    # 🔥 FIX REAL (PyTorch 2.6 + NumPy novo)
    torch.serialization.add_safe_globals([np._core.multiarray.scalar])

    model = DPRNNTasNet.from_pretrained(
        "mpariente/DPRNNTasNet-ks2_WHAM_sepclean"
    )

    model.eval()

    wav = waveform.squeeze(1)

    t0 = time.time()

    with torch.no_grad():
        out = model(wav)

    t1 = time.time()

    s1 = out[0,0].detach().cpu().numpy()
    s2 = out[0,1].detach().cpu().numpy()

    return s1, s2, t1 - t0

def save_outputs(s1, s2, model_name):
    # normalizar antes de salvar
    s1 = s1 / (np.max(np.abs(s1)) + 1e-9)
    s2 = s2 / (np.max(np.abs(s2)) + 1e-9)

    sf.write(f"{model_name}_source1.wav", s1, 8000)
    sf.write(f"{model_name}_source2.wav", s2, 8000)

# =========================
# BENCHMARK
# =========================
def benchmark():
    waveform = load_audio()

    results = []

    models = {
        "ConvTasNet": run_convtasnet,
        "DPRNN": run_dprnn,
        "SepFormer": run_sepformer,
    }

    for name, fn in models.items():
        print(f"\nRodando {name}...")

        s1, s2, elapsed = fn(waveform)

        # 🔥 salvar outputs
        save_outputs(s1, s2, name)

        corr, leakage = compute_metrics(s1, s2)

        results.append({
            "Model": name,
            "Time (s)": elapsed,
            "Correlation": corr,
            "Leakage": leakage
        })

    df = pd.DataFrame(results)
    print("\n=== RESULTADOS ===")
    print(df)

    df.to_csv("benchmark_results.csv", index=False)


if __name__ == "__main__":
    benchmark()