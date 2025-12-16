import numpy as np
from backend.inference.sign_inference import SignInference

ai = SignInference()

# Fake frame (black image)
dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)

result = ai.predict(dummy_frame)
print("Result:", result)
