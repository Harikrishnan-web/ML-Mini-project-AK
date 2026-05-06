import tkinter as tk
from tkinter import messagebox
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

data = pd.DataFrame({
    "product": [
        "iphone 14", "samsung galaxy", "oneplus mobile", "realme phone",
        "dell laptop", "hp laptop", "asus gaming laptop", "macbook air",
        "sony headphones", "boat earphones", "jbl speaker", "lg smart tv",
        "samsung tv", "canon camera", "nikon dslr", "apple ipad",

        "t shirt cotton", "denim jeans", "formal shirt", "casual shirt",
        "winter jacket", "hoodie", "track pants", "sports shorts",
        "saree silk", "kurta", "blazer", "sweater wool",

        "rice bag", "wheat flour", "atta", "milk packet", "curd", "butter",
        "cheese", "chocolate", "biscuits", "maggi noodles",
        "sunflower oil", "sugar", "salt", "tea powder", "coffee",

        "washing machine", "refrigerator", "microwave oven", "gas stove",
        "induction stove", "air conditioner", "cooler", "ceiling fan",
        "water purifier", "mixer grinder", "electric kettle",

        "watch", "smart watch", "sunglasses", "wallet", "belt",
        "handbag", "backpack", "gold chain", "silver ring"
    ],
    "category": [
        *["Electronics"]*16,
        *["Clothing"]*12,
        *["Grocery"]*15,
        *["Appliances"]*11,
        *["Accessories"]*9
    ]
})

vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(data["product"])

model = MultinomialNB()
model.fit(X, data["category"])

def predict_category():
    user_input = entry.get()

    if user_input == "":
        messagebox.showwarning("Warning", "Enter product name")
        return

    transformed = vectorizer.transform([user_input])
    prediction = model.predict(transformed)

    result_label.config(text="Prediction: " + prediction[0])

root = tk.Tk()
root.title("Smart Product Category Predictor")
root.geometry("500x380")
root.config(bg="#1e1e2f")

tk.Label(root, text="Product Category Predictor",
         font=("Arial", 18, "bold"),
         bg="#1e1e2f", fg="white").pack(pady=15)

frame = tk.Frame(root, bg="#2c2c3e", padx=20, pady=20)
frame.pack(pady=10)

tk.Label(frame, text="Enter Product Name",
         bg="#2c2c3e", fg="white").pack(anchor="w")

entry = tk.Entry(frame, width=35)
entry.pack(pady=10)

tk.Button(root, text="Predict",
          width=18,
          bg="#4CAF50", fg="white",
          command=predict_category).pack(pady=15)

result_label = tk.Label(root, text="Prediction: ",
                        font=("Arial", 14),
                        bg="#1e1e2f", fg="#00ffcc")
result_label.pack(pady=20)

tk.Label(root, text="AI Mini Project",
         bg="#1e1e2f", fg="gray").pack(side="bottom", pady=10)

root.mainloop()
