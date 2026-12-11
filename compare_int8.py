import time
import numpy as np
import onnxruntime as ort

FP32_MODEL = "checkpoints/cinenet_v1.onnx"
INT8_MODEL = "checkpoints/cinenet_v1_int8.onnx"

options = ort.SessionOptions()
options.intra_op_num_threads = 4
options.inter_op_num_threads = 1
options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

fp32 = ort.InferenceSession(
    FP32_MODEL,
    sess_options=options,
    providers=["CPUExecutionProvider"]
)

int8 = ort.InferenceSession(
    INT8_MODEL,
    sess_options=options,
    providers=["CPUExecutionProvider"]
)

def benchmark(session, data, runs=100):
    for _ in range(20):
        session.run(["output"], {"input": data})

    times = []

    for _ in range(runs):
        start = time.perf_counter()
        output = session.run(["output"], {"input": data})[0]
        times.append((time.perf_counter() - start) * 1000)

    return output, np.mean(times), np.median(times)

print("\nCineNet FP32 vs INT8")
print("=" * 65)

for size in [128, 256]:
    np.random.seed(42)

    data = np.random.rand(
        1, 3, size, size
    ).astype(np.float32)

    fp_output, fp_avg, fp_med = benchmark(fp32, data)
    int_output, int_avg, int_med = benchmark(int8, data)

    difference = np.abs(fp_output - int_output)

    print(f"\nResolution: {size}x{size}")
    print(f"FP32 average: {fp_avg:.3f} ms")
    print(f"INT8 average: {int_avg:.3f} ms")
    print(f"FP32 FPS: {1000/fp_avg:.2f}")
    print(f"INT8 FPS: {1000/int_avg:.2f}")
    print(f"Speed ratio: {fp_avg/int_avg:.2f}x")
    print(f"Maximum output difference: {difference.max():.8f}")
    print(f"Mean output difference: {difference.mean():.8f}")

print("\nComparison complete.")
