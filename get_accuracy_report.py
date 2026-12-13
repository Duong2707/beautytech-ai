import tensorflow as tf
import numpy as np
import os
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import cv2

# 1. Load mô hình TFLite
interpreter = tf.lite.Interpreter(model_path="skin_model.tflite")
interpreter.allocate_tensors()
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

# 2. Đường dẫn tới tập Test (Sửa lại nếu cấu trúc thư mục của bạn khác)
test_dir = "dataset_binary/test" 
# Ví dụ: dataset_binary/test/acne và dataset_binary/test/normal

class_names = ['Acne', 'Normal'] # Sửa lại theo tên thư mục thực tế của bạn
true_labels = []
pred_labels = []

# 3. Quét qua tập test và dự đoán
for label_idx, class_name in enumerate(class_names):
    class_dir = os.path.join(test_dir, class_name)
    if not os.path.exists(class_dir): continue
    
    for img_name in os.listdir(class_dir):
        img_path = os.path.join(class_dir, img_name)
        img = cv2.imread(img_path)
        if img is None: continue
        
        # Tiền xử lý ảnh (Resize theo đúng input của model, thường là 224x224)
        img_resized = cv2.resize(img, (224, 224))
        img_input = np.expand_dims(img_resized, axis=0).astype(np.float32) / 255.0
        
        # Chạy inference
        interpreter.set_tensor(input_details[0]['index'], img_input)
        interpreter.invoke()
        output_data = interpreter.get_tensor(output_details[0]['index'])
        
        pred_idx = np.argmax(output_data)
        
        true_labels.append(label_idx)
        pred_labels.append(pred_idx)

# 4. In báo cáo ra màn hình (Chụp ảnh Terminal chỗ này)
print("\n--- BÁO CÁO ĐỘ CHÍNH XÁC (CLASSIFICATION REPORT) ---")
print(classification_report(true_labels, pred_labels, target_names=class_names))

# 5. Vẽ Ma trận nhầm lẫn (Confusion Matrix) (Chụp ảnh cửa sổ hiện ra)
cm = confusion_matrix(true_labels, pred_labels)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
plt.title('Confusion Matrix - Skin Analysis Model')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.savefig('confusion_matrix.png') # Lưu thành ảnh
plt.show()