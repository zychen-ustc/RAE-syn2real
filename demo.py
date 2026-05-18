import faiss
import numpy as np

print("FAISS from:", faiss.__file__)
print("FAISS version:", getattr(faiss, "__version__", "no __version__"))

d = 768
nlist = 1024
m = 16  # PQ subquantizers

# 1) Make some fake data
xt = np.random.randn(50000, d).astype('float32')     # training data (enough for IVF+PQ)
xb = np.random.randn(100000, d).astype('float32')    # database
ids = np.arange(xb.shape[0], dtype='int64')          # ids

# 2) CPU IVF-PQ index
index_cpu = faiss.index_factory(d, f"IVF{nlist},PQ{m}")
index_cpu.train(xt)      # expect "clustering ... points ..." warnings, but NO crash

# 3) Long-lived GPU resources
gpu_res = faiss.StandardGpuResources()

# 4) Move to GPU (single GPU, device 0)
index_gpu = faiss.index_cpu_to_gpu(gpu_res, 0, index_cpu)

# 5) Add in safe batches
B = 50000
for start in range(0, xb.shape[0], B):
    end = min(start + B, xb.shape[0])
    fb = np.ascontiguousarray(xb[start:end], dtype='float32')
    ib = np.ascontiguousarray(ids[start:end], dtype='int64')
    index_gpu.add_with_ids(fb, ib)

# 6) Query
xq = np.random.randn(10, d).astype('float32')
D, I = index_gpu.search(xq, 5)
print("GPU IVF-PQ OK", D.shape, I.shape)
