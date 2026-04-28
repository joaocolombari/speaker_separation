# ===============================================================
# SepFormer v2.1
# CPU + ONNX + ONNXRuntime + INT8 + STREAMING
#
# CORREÇÃO REAL:
# O erro vinha de usar sb_model.mods (ModuleDict sem forward)
#
# SOLUÇÃO:
# Exportar diretamente o método separate_batch()
# via wrapper funcional correto.
#
# ===============================================================

!pip -q install speechbrain torchaudio soundfile librosa onnx onnxscript onnxruntime

import os
import gc
import time
import torch
import torchaudio
import numpy as np
import onnxruntime as ort

from speechbrain.inference.separation import SepformerSeparation
from onnxruntime.quantization import quantize_dynamic, QuantType

# ===============================================================
# CONFIG
# ===============================================================
AUDIO_FILE   = "mixed_speech_2_sources.wav"
TARGET_SR    = 8000
DEVICE       = "cpu"

CHUNK_SEC    = 1.0
OVERLAP_SEC  = 0.10

N_THREADS = os.cpu_count()

torch.set_num_threads(N_THREADS)

try:
    torch.set_num_interop_threads(max(1, N_THREADS // 2))
except:
    pass

print("================================================")
print("SepFormer TURBO v2.1")
print("================================================")
print("Device :", DEVICE.upper())
print("Threads:", torch.get_num_threads())

# ===============================================================
# FUNÇÕES
# ===============================================================
def correlacao(a, b):
    a = a.flatten()
    b = b.flatten()

    n = min(len(a), len(b))
    a = a[:n]
    b = b[:n]

    c = torch.corrcoef(torch.stack([a, b]))
    return c[0,1].item()


def extrair_fontes_np(x):

    # [1,T,2]
    if x.ndim == 3:
        A = x[0,:,0]
        B = x[0,:,1]

    # [T,2]
    elif x.ndim == 2:
        A = x[:,0]
        B = x[:,1]

    else:
        raise RuntimeError(f"Formato inesperado {x.shape}")

    return A, B


def tamanho_mb(path):
    return os.path.getsize(path)/(1024**2)

# ===============================================================
# LOAD MODELO
# ===============================================================
print("\nCarregando modelo...\n")

sb_model = SepformerSeparation.from_hparams(
    source="speechbrain/sepformer-libri2mix",
    savedir="tmp_sepformer_v21",
    run_opts={"device":"cpu"}
)

# ===============================================================
# WRAPPER CORRETO
# ===============================================================
class ONNXWrapper(torch.nn.Module):
    def _init_(self, model):
        super()._init_()
        self.model = model

    def forward(self, x):
        return self.model.separate_batch(x)

wrapper = ONNXWrapper(sb_model).eval()

# ===============================================================
# EXPORT ONNX
# ===============================================================
onnx_fp32 = "sepformer_v21.onnx"
onnx_int8 = "sepformer_v21_int8.onnx"

print("Exportando ONNX...\n")

dummy = torch.randn(1, TARGET_SR)

torch.onnx.export(
    wrapper,
    dummy,
    onnx_fp32,
    input_names=["input"],
    output_names=["output"],
    dynamic_axes={
        "input": {1: "samples"},
        "output": {1: "samples"}
    },
    opset_version=18,
    dynamo=False   # usa exporter legacy -> mais compatível
)

print("✓ Export ONNX OK")

# ===============================================================
# QUANTIZAÇÃO
# ===============================================================
print("\nQuantizando...\n")

quantize_dynamic(
    onnx_fp32,
    onnx_int8,
    weight_type=QuantType.QInt8
)

print("✓ Quantização concluída")
print(f"FP32 : {tamanho_mb(onnx_fp32):.2f} MB")
print(f"INT8 : {tamanho_mb(onnx_int8):.2f} MB")

# ===============================================================
# ONNX SESSION
# ===============================================================
sess_opt = ort.SessionOptions()
sess_opt.intra_op_num_threads = N_THREADS
sess_opt.inter_op_num_threads = max(1, N_THREADS // 2)
sess_opt.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

session = ort.InferenceSession(
    onnx_int8,
    sess_options=sess_opt,
    providers=["CPUExecutionProvider"]
)

# ===============================================================
# LOAD AUDIO
# ===============================================================
wav, sr = torchaudio.load(AUDIO_FILE)

if wav.shape[0] > 1:
    wav = wav.mean(dim=0, keepdim=True)

if sr != TARGET_SR:
    wav = torchaudio.functional.resample(wav, sr, TARGET_SR)
    sr = TARGET_SR

audio = wav.squeeze(0).numpy().astype(np.float32)

duracao = len(audio)/sr

print(f"\nÁudio carregado: {duracao:.3f}s")

# ===============================================================
# STREAMING
# ===============================================================
chunk   = int(CHUNK_SEC * sr)
overlap = int(OVERLAP_SEC * sr)
hop     = chunk - overlap

N = len(audio)

outA = np.zeros(N, dtype=np.float32)
outB = np.zeros(N, dtype=np.float32)
weight = np.zeros(N, dtype=np.float32)

window = np.hanning(chunk).astype(np.float32)

# ===============================================================
# INFERÊNCIA
# ===============================================================
print("\nExecutando ONNX Runtime...\n")

t0 = time.time()

pos = 0
blocos = 0

while pos < N:

    end = min(pos + chunk, N)

    seg = audio[pos:end]

    if len(seg) < chunk:
        seg = np.pad(seg, (0, chunk-len(seg)))

    inp = seg.reshape(1, -1).astype(np.float32)

    est = session.run(None, {"input": inp})[0]

    A, B = extrair_fontes_np(est)

    valid = min(chunk, N-pos)

    outA[pos:pos+valid] += A[:valid] * window[:valid]
    outB[pos:pos+valid] += B[:valid] * window[:valid]
    weight[pos:pos+valid] += window[:valid]

    pos += hop
    blocos += 1

tempo = time.time() - t0

# ===============================================================
# NORMALIZAÇÃO
# ===============================================================
weight = np.maximum(weight, 1e-8)

outA /= weight
outB /= weight

# ===============================================================
# MÉTRICAS
# ===============================================================
A_t = torch.tensor(outA)
B_t = torch.tensor(outB)

corr = correlacao(A_t, B_t)
rtf = tempo / duracao

# ===============================================================
# SAVE
# ===============================================================
torchaudio.save("turbo_v21_fonte_A.wav", A_t.unsqueeze(0), sr)
torchaudio.save("turbo_v21_fonte_B.wav", B_t.unsqueeze(0), sr)

# ===============================================================
# RESULTADOS
# ===============================================================
print("\n================================================")
print("RESULTADOS")
print("================================================")
print(f"Tem