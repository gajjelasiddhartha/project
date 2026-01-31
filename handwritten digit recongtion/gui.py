import tkinter as tk
from tkinter import messagebox
import numpy as np
from PIL import Image, ImageDraw, ImageOps
import main  # Import our existing model logic

class DigitApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Handwritten Digit Recognizer")
        
        # Train model on startup
        self.status_label = tk.Label(root, text="Training Model... Please wait.", font=("Helvetica", 12))
        self.status_label.pack(pady=10)
        self.root.update()
        
        # Load data and train (using a subset for speed, or full if preferred)
        X, y = main.load_data()
        X = X / 255.0
        # Use a larger subset for better accuracy in the GUI (e.g., 20k)
        # or just use the same logic as main.py for consistency.
        # Let's use 10000 for a good balance of speed/accuracy for the GUI.
        limit = 10000 
        self.knn = main.train_knn(X[:limit], y[:limit], k=3)
        
        self.status_label.config(text="Model Ready! Draw a digit.")
        
        # Canvas for drawing
        self.canvas_width = 280
        self.canvas_height = 280
        self.canvas = tk.Canvas(root, width=self.canvas_width, height=self.canvas_height, bg="black")
        self.canvas.pack(pady=20)
        
        self.canvas.bind("<B1-Motion>", self.paint)
        
        # Image object to draw on (in memory)
        self.image = Image.new("L", (self.canvas_width, self.canvas_height), 0)
        self.draw = ImageDraw.Draw(self.image)
        
        # Buttons
        btn_frame = tk.Frame(root)
        btn_frame.pack(pady=10)
        
        self.predict_btn = tk.Button(btn_frame, text="Predict", command=self.predict_digit, font=("Helvetica", 14))
        self.predict_btn.pack(side=tk.LEFT, padx=10)
        
        self.clear_btn = tk.Button(btn_frame, text="Clear", command=self.clear_canvas, font=("Helvetica", 14))
        self.clear_btn.pack(side=tk.LEFT, padx=10)
        
    def paint(self, event):
        # Draw on the canvas
        x1, y1 = (event.x - 10), (event.y - 10)
        x2, y2 = (event.x + 10), (event.y + 10)
        self.canvas.create_oval(x1, y1, x2, y2, fill="white", outline="white")
        
        # Draw on the PIL image (in memory)
        self.draw.ellipse([x1, y1, x2, y2], fill=255, outline=255)

    def clear_canvas(self):
        self.canvas.delete("all")
        self.image = Image.new("L", (self.canvas_width, self.canvas_height), 0)
        self.draw = ImageDraw.Draw(self.image)
        self.status_label.config(text="Draw a digit.")

    def predict_digit(self):
        # 1. Resize to 28x28
        img = self.image.resize((28, 28))
        
        # 2. Convert to numpy array and normalize
        img_array = np.array(img)
        img_array = img_array / 255.0
        
        # 3. Flatten to (1, 784)
        img_flattened = img_array.reshape(1, -1)
        
        # 4. Predict
        prediction = self.knn.predict(img_flattened)[0]
        self.status_label.config(text=f"Prediction: {prediction}", font=("Helvetica", 16, "bold"), fg="green")

if __name__ == "__main__":
    root = tk.Tk()
    app = DigitApp(root)
    root.mainloop()
