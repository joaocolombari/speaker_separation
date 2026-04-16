import soundfile as sf
import torch
import torchaudio.functional as F

TARGET_SR = 8000

# carregar dois áudios
s1, sr1 = sf.read(r"LibriSpeech\dev-clean\84\121123\84-121123-0002.flac")
s2, sr2 = sf.read(r"LibriSpeech\dev-clean\84\121550\84-121550-0000.flac")

# converter para mono
if len(s1.shape) > 1:
    s1 = s1.mean(axis=1)
if len(s2.shape) > 1:
    s2 = s2.mean(axis=1)

# converter para tensor
s1 = torch.tensor(s1).float().unsqueeze(0)  # (1, samples)
s2 = torch.tensor(s2).float().unsqueeze(0)

# 🔥 resample se necessário
if sr1 != TARGET_SR:
    s1 = F.resample(s1, sr1, TARGET_SR)
if sr2 != TARGET_SR:
    s2 = F.resample(s2, sr2, TARGET_SR)

# garantir mesmo tamanho
min_len = min(s1.shape[1], s2.shape[1])
s1 = s1[:, :min_len]
s2 = s2[:, :min_len]

# 🔥 normalização
s1 = s1 / s1.abs().max()
s2 = s2 / s2.abs().max()

# 🔥 controle de SNR (opcional)
snr_db = 0
scale = 10 ** (-snr_db / 20)
mix = s1 + scale * s2

# evitar clipping
mix = mix / mix.abs().max()

# salvar (volta pra numpy)
sf.write("mix.wav", mix.squeeze().numpy(), TARGET_SR)
sf.write("s1.wav", s1.squeeze().numpy(), TARGET_SR)
sf.write("s2.wav", s2.squeeze().numpy(), TARGET_SR)

print("Mix pronto em 8 kHz ✔")