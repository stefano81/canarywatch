#!/usr/bin/env bash
# 30-second GPU sanity job: CUDA visible, one real training step, state
# save/load. Run this BEFORE submitting any array — a node with a busy or
# mis-mounted GPU fails here in seconds instead of burning an allocation.
#
#   bsub -gpu "num=1:gmem=8000" -n 4 -M 16000 -W 00:15 \
#        -o out/cw_gpucheck_%J.out -e out/cw_gpucheck_%J.err \
#        bash scripts/smoke_gpu.sh
set -euo pipefail
source scripts/env.sh

uv run python - <<'EOF'
import torch
import torch.nn as nn

assert torch.cuda.is_available(), "no CUDA device visible"
device = "cuda"
print("[gpu]", torch.cuda.get_device_name(0))

model = nn.Sequential(nn.Flatten(), nn.Linear(3072, 10)).to(device)
opt = torch.optim.Adam(model.parameters())
x = torch.randn(64, 3, 32, 32, device=device)
y = torch.randint(0, 10, (64,), device=device)

loss = nn.CrossEntropyLoss()(model(x), y)
loss.backward()
opt.step()
assert torch.isfinite(loss), "non-finite loss on first step"

torch.save(model.state_dict(), "/tmp/cw_gpucheck.pt")
model.load_state_dict(torch.load("/tmp/cw_gpucheck.pt", map_location=device))
print(f"GPU SMOKE OK (loss {loss.item():.3f}, step + save + load round-trip)")
EOF
echo "=== smoke_gpu: DONE ==="
