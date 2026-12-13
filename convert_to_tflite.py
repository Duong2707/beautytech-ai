import torch
import torch.nn as nn
import torchvision.models as models
import subprocess
import tensorflow as tf
import os

# Khai báo biến môi trường để tránh lỗi DLL
os.environ["CUDA_VISIBLE_DEVICES"] = ""

def convert():
    print("--- BẮT ĐẦU QUÁ TRÌNH CHUYỂN ĐỔI ---")
    
    # 1. KHỞI TẠO LẠI CẤU TRÚC RESNET50 Y HỆT LÚC TRAIN
    model = models.resnet50(weights=None) # Không tải trọng số mạng về, vì ta đã có file .pth
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, 2) # 2 class: Da mụn và Da thường
    
    # 2. LOAD TRỌNG SỐ TỪ FILE .PTH
    print("Đang load trọng số từ skin_acne_model.pth...")
    model.load_state_dict(torch.load("skin_acne_model.pth", map_location=torch.device('cpu')))
    
    # 3. CHUYỂN SANG CHẾ ĐỘ EVAL (Bắt buộc)
    model.eval()

    # 4. XUẤT SANG ONNX
    dummy_input = torch.randn(1, 3, 224, 224) # PyTorch dùng NCHW
    onnx_path = "skin_model.onnx"
    
    print("Đang xuất sang ONNX...")
    torch.onnx.export(
        model, 
        dummy_input, 
        onnx_path,
        export_params=True,
        opset_version=12,
        do_constant_folding=True,
        input_names=['input'],
        output_names=['output'],
        dynamic_axes={'input': {0: 'batch_size'}, 'output': {0: 'batch_size'}}
    )
    
    # 5. CHUYỂN ONNX SANG TENSORFLOW
    print("Đang chuyển đổi sang TensorFlow (quá trình này có thể mất vài phút)...")
    # Thêm cờ -osd để đảm bảo giữ nguyên thứ tự kênh (tránh lỗi đảo màu)
    subprocess.run(["onnx2tf", "-i", onnx_path, "-o", "tf_model", "-osd"])
    
    # 6. CHUYỂN SANG TFLITE
    print("Đang nén thành file .tflite...")
    converter = tf.lite.TFLiteConverter.from_saved_model("tf_model")
    # Tối ưu hóa kích thước file
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    tflite_model = converter.convert()

    tflite_filename = "skin_model.tflite"
    with open(tflite_filename, 'wb') as f:
        f.write(tflite_model)

    print(f"--- THÀNH CÔNG! Đã tạo file: {tflite_filename} ---")
    print("Bây giờ bạn hãy copy file này vào thư mục assets/models/ của App React Native.")

if __name__ == "__main__":
    convert()