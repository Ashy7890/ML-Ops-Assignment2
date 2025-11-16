from sklearn.datasets import fetch_olivetti_faces
from PIL import Image
import numpy as np

data = fetch_olivetti_faces()
img = data.images[0]
arr = (img * 255).astype('uint8')
Image.fromarray(arr).save('sample0.png')
print("Saved sample0.png")
