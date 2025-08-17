import onnxruntime as rt
import numpy as np

# Assuming your ONNX model is named "model.onnx"
# and your test data is X_test (a NumPy array)
sess = rt.InferenceSession(".\\yolox-yolo-x-float.onnx", 
                        #    providers=['CPUExecutionProvider'])
                           providers=['QNNExecutionProvider'])
# sess = rt.InferenceSession(".\\yolox-yolo-x-float.onnx", providers=['QNNExecutionProvider'])
input_name = sess.get_inputs()[0].name
label_name = sess.get_outputs()[0].name

print(input_name)
print(label_name)

# Example input data (replace with your actual data)

i=0
while True:
    image = np.random.rand(1, 3, 640, 640) # Example: Batch size 1, 3 channels, 224x224 image
    pred = sess.run([label_name], {input_name: image.astype(np.float32)})[0]
    i += 1
    if i % 100 == 0: 
        from datetime import datetime
        print ( datetime.now().isoformat() )
        print(pred)
print(1)