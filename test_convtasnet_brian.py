import torch
import torchaudio.functional as F
import soundfile as sf
import torchaudio
import numpy as np

# modelo
bundle = torchaudio.pipelines.CONVTASNET_BASE_LIBRI2MIX
model = bundle.get_model()
model.eval()

# carregar áudio
data, sr = sf.read("mixed_speech_2_sources.wav")

# mono
if len(data.shape) > 1:
    data = data.mean(axis=1)

# tensor
waveform = torch.tensor(data).float().unsqueeze(0).unsqueeze(0)

# ✅ RESAMPLE CORRETO
waveform = F.resample(waveform, sr, 8000)

waveform = waveform / (waveform.abs().max() + 1e-9)

# inferência
with torch.no_grad():
    separated = model(waveform)

# salvar
for i in range(2):
    audio = separated[0, i].numpy()

    # normalização (melhora MUITO)
    audio = audio / (np.max(np.abs(audio)) + 1e-9)

    sf.write(f"source{i+1}.wav", audio, 8000)

corr = np.corrcoef(
    separated[0,0].numpy(),
    separated[0,1].numpy()
)[0,1]

leakage = np.sum(
    (separated[0,0].numpy() * separated[0,1].numpy())**2
)
print("Correlação entre fontes:", corr)

print("Done!")