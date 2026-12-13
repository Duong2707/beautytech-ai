import tensorflow as tf
import numpy as np
import time
import psutil
import os

def get_memory_usage():
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / (1024 * 1024) # Trả về MB

# 1. Đo RAM trước khi load model
mem_before = get_memory_usage()
print(f"RAM trước khi chạy: {mem_before:.2f} MB")

# 2. Load mô hình TFLite (giống hệt trên App)
interpreter = tf.lite.Interpreter(model_path="skin_model.tflite")
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

# Tạo 1 ảnh giả lập (dummy input) giống kích thước ảnh thật
input_data = np.array(np.random.random_sample(input_details[0]['shape']), dtype=np.float32)
interpreter.set_tensor(input_details[0]['index'], input_data)

# 3. Đo RAM sau khi load model
mem_after = get_memory_usage()
print(f"RAM sau khi load model: {mem_after:.2f} MB")
print(f"--> TỔNG RAM TIÊU HAO: {mem_after - mem_before:.2f} MB")

# 4. Đo Latency (Chạy 10 lần lấy trung bình)
num_runs = 10
start_time = time.time()

for _ in range(num_runs):
    interpreter.invoke()

end_time = time.time()
avg_latency = ((end_time - start_time) / num_runs) * 1000 # Đổi ra mili-giây
print(f"--> ĐỘ TRỄ SUY LUẬN TRUNG BÌNH: {avg_latency:.2f} ms")