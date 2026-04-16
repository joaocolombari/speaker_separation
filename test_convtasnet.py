import torch
import soundfile as sf
import torchaudio

bundle = torchaudio.pipelines.CONVTASNET_BASE_LIBRI2MIX
model = bundle.get_model()
model.eval()

data, sr = sf.read("mix.wav")

# garantir formato
waveform = torch.tensor(data).float().unsqueeze(0).unsqueeze(0)

# 🔥 só verifica
assert sr == 8000, "Áudio não está em 8 kHz"

with torch.no_grad():
    separated = model(waveform)

sf.write("source1.wav", separated[0,0].numpy(), sr)
sf.write("source2.wav", separated[0,1].numpy(), sr)

print("Separação pronta ✔")