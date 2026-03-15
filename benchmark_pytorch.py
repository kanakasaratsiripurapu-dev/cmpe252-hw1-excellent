# benchmark_pytorch.py
# PyTorch benchmark for FC layer: comparing FP32 (TF32 disabled) vs FP32 (TF32 enabled)
# Kanaka Sarat Siripurapu, 019132776
# CMPE 252

import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np
import csv

device = torch.device("cuda")

# simple FC model with 3 layers
class FCModel(nn.Module):
    def __init__(self, inp, hid, out):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(inp, hid),
            nn.ReLU(),
            nn.Linear(hid, hid),
            nn.ReLU(),
            nn.Linear(hid, out)
        )
    def forward(self, x):
        return self.net(x)

def time_forward(model, x, warmup_runs=50, num_iters=200):
    # warmup first so GPU clocks ramp up
    for _ in range(warmup_runs):
        model(x)
    torch.cuda.synchronize()

    t_start = torch.cuda.Event(enable_timing=True)
    t_end = torch.cuda.Event(enable_timing=True)

    torch.cuda.synchronize()
    t_start.record()
    for _ in range(num_iters):
        model(x)
    t_end.record()
    torch.cuda.synchronize()

    elapsed = t_start.elapsed_time(t_end)  # in ms
    return elapsed / num_iters

# different configs to test
configs = [
    # (batch_size, input_dim, hidden_dim, output_dim)
    (32,  256,  256,  256),
    (32,  512,  512,  512),
    (32,  1024, 1024, 1024),
    (64,  1024, 1024, 1024),
    (128, 1024, 1024, 1024),
    (256, 1024, 1024, 1024),
    (512, 1024, 1024, 1024),
    (32,  2048, 2048, 2048),
    (64,  2048, 2048, 2048),
    (128, 2048, 2048, 2048),
    (256, 2048, 2048, 2048),
    (32,  4096, 4096, 4096),
    (64,  4096, 4096, 4096),
    (128, 4096, 4096, 4096),
]

print(f"Running on: {torch.cuda.get_device_name(0)}")
print(f"PyTorch {torch.__version__}, CUDA {torch.version.cuda}\n")

all_results = []

for bs, in_dim, h_dim, out_dim in configs:
    print(f"Config: batch={bs}, dim={in_dim}")

    x = torch.randn(bs, in_dim, device=device)

    # total flops for the 3 linear layers
    total_flops = 2 * bs * (in_dim*h_dim + h_dim*h_dim + h_dim*out_dim)

    # --- mode 1: pure FP32, no tensor cores ---
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    model1 = FCModel(in_dim, h_dim, out_dim).to(device)
    t_fp32 = time_forward(model1, x)
    tflops_fp32 = (total_flops / (t_fp32 / 1000)) / 1e12

    # --- mode 2: TF32 on tensor cores ---
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    model2 = FCModel(in_dim, h_dim, out_dim).to(device)
    t_tf32 = time_forward(model2, x)
    tflops_tf32 = (total_flops / (t_tf32 / 1000)) / 1e12

    su = t_fp32 / t_tf32
    print(f"  FP32: {t_fp32:.4f} ms ({tflops_fp32:.3f} TFLOPS)")
    print(f"  TF32: {t_tf32:.4f} ms ({tflops_tf32:.3f} TFLOPS)")
    print(f"  Speedup: {su:.2f}x\n")

    all_results.append({
        "batch": bs, "dim": in_dim,
        "fp32_ms": t_fp32, "tf32_ms": t_tf32,
        "fp32_tflops": tflops_fp32, "tf32_tflops": tflops_tf32,
        "speedup": su
    })

# save to csv
with open("pytorch_results.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=all_results[0].keys())
    w.writeheader()
    w.writerows(all_results)
print("Saved pytorch_results.csv")

# --- plotting ---
labels = [f"b{r['batch']}\nn{r['dim']}" for r in all_results]
fp32_lat = [r["fp32_ms"] for r in all_results]
tf32_lat = [r["tf32_ms"] for r in all_results]
fp32_tp = [r["fp32_tflops"] for r in all_results]
tf32_tp = [r["tf32_tflops"] for r in all_results]
sus = [r["speedup"] for r in all_results]

xpos = np.arange(len(labels))
w = 0.35

# latency plot
fig, ax = plt.subplots(figsize=(14, 5))
ax.bar(xpos - w/2, fp32_lat, w, label="FP32 (no TF32)", color="steelblue")
ax.bar(xpos + w/2, tf32_lat, w, label="TF32 enabled", color="seagreen")
ax.set_ylabel("Latency (ms)")
ax.set_title("FC Forward Pass Latency")
ax.set_xticks(xpos)
ax.set_xticklabels(labels, fontsize=7)
ax.legend()
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig("pytorch_latency.png", dpi=150)
plt.show()

# throughput plot
fig, ax = plt.subplots(figsize=(14, 5))
ax.bar(xpos - w/2, fp32_tp, w, label="FP32 (no TF32)", color="steelblue")
ax.bar(xpos + w/2, tf32_tp, w, label="TF32 enabled", color="seagreen")
ax.set_ylabel("TFLOPS")
ax.set_title("FC Forward Pass Throughput")
ax.set_xticks(xpos)
ax.set_xticklabels(labels, fontsize=7)
ax.legend()
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig("pytorch_throughput.png", dpi=150)
plt.show()

# speedup plot
fig, ax = plt.subplots(figsize=(14, 5))
bar_colors = ["seagreen" if s > 1.0 else "tomato" for s in sus]
ax.bar(xpos, sus, color=bar_colors)
ax.axhline(1.0, color="gray", ls="--", lw=1)
ax.set_ylabel("Speedup")
ax.set_title("TF32 Speedup over FP32")
ax.set_xticks(xpos)
ax.set_xticklabels(labels, fontsize=7)
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig("pytorch_speedup.png", dpi=150)
plt.show()
