import tkinter as tk
from tkinter import ttk, messagebox
import joblib
import numpy as np
import os
import warnings
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)

class CropPredictionApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Crop Prediction System")
        self.root.geometry("1000x700")
        self.root.resizable(False, False)

        # Colors
        self.bg_color = "#F0F4F8"
        self.primary_color = "#1B5E20"
        self.secondary_color = "#4CAF50"
        self.accent_color = "#81C784"
        self.root.configure(bg=self.bg_color)

        # Load model and preprocessors
        self.load_model()

        # Build GUI
        self.create_ui()

    def load_model(self):
        """Loading trained model, scaler, and encoders"""
        try:
            model_dir = "./models"
            self.model = joblib.load(os.path.join(model_dir, "final_model.pkl"))
            self.scaler = joblib.load(os.path.join(model_dir, "scaler.pkl"))
            self.target_encoder = joblib.load(os.path.join(model_dir, "target_label_encoder.pkl"))
            self.feature_encoders = joblib.load(os.path.join(model_dir, "feature_encoders.pkl"))

            print(" Model and preprocessors loaded successfully!")


        except Exception as e:
            messagebox.showerror("Error", f"Cannot load model or preprocessors:\n{e}")
            self.root.destroy()

    def create_ui(self):
        """Create GUI layout"""
        header = tk.Frame(self.root, bg=self.primary_color, height=100)
        header.pack(fill=tk.X)
        header.pack_propagate(False)

        tk.Label(
            header,
            text="\uf06c  Smart Crop Prediction System",  # fas fa-seedling
            font=("FontAwesome", 26, "bold"),
            bg=self.primary_color,
            fg="white"
        ).pack(pady=15)

        tk.Label(
            header,
            text="AI-Powered Crop Recommendation",
            font=("Helvetica", 10),
            bg=self.primary_color,
            fg="#C8E6C9"
        ).pack()

        # --- Main container (split left/right) ---
        main_container = tk.Frame(self.root, bg=self.bg_color)
        main_container.pack(pady=20, padx=30, fill=tk.BOTH, expand=True)

        # Left side: input area
        left_frame = tk.Frame(main_container, bg=self.bg_color)
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 15))

        instruction = tk.Label(
            left_frame,
            text="\uf15c  Enter your soil and weather parameters below:",
            font=("FontAwesome", 11, "bold"),
            bg=self.bg_color,
            fg=self.primary_color
        )
        instruction.pack(pady=(0, 20))

        input_frame = tk.Frame(left_frame, bg="white", relief=tk.RAISED, bd=2)
        input_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        self.inputs = {}
        parameters = [
            ("\uf06c  Nitrogen (N)", "N", "kg/ha", "0–140"),
            ("\uf492  Phosphorus (P)", "P", "kg/ha", "5–145"),
            ("\uf0c3  Potassium (K)", "K", "kg/ha", "5–205"),
            ("\uf5d2  pH Level", "Ph", "", "3.5–9.9"),
            ("\uf2c9  Temperature", "temperature", "°C", "8–44"),
            ("\uf043  Humidity", "humidity", "%", "14–100"),
            ("\uf740  Rainfall", "rainfall", "mm", "20–300"),
        ]

        for label, key, unit, rng in parameters:
            self.create_input_row(input_frame, label, key, unit, rng)

        # Soil color dropdown if encoder is available
        if 'Soilcolor' in self.feature_encoders:
            self.create_soil_color_dropdown(input_frame)

        # Buttons under left input section
        btn_frame = tk.Frame(left_frame, bg=self.bg_color)
        btn_frame.pack(pady=20)

        tk.Button(
            btn_frame,
            text="\uf0c2  PREDICT CROP",  # fas fa-magic
            font=("FontAwesome", 14, "bold"),
            bg=self.secondary_color,
            fg="white",
            activebackground=self.accent_color,
            command=self.make_prediction,
            width=20,
            height=2
        ).pack(side=tk.LEFT, padx=10)

        tk.Button(
            btn_frame,
            text="\uf2ed  CLEAR",  # fas fa-trash
            font=("FontAwesome", 12),
            bg="#FF6B6B",
            fg="white",
            command=self.clear_inputs,
            width=12,
            height=2
        ).pack(side=tk.LEFT, padx=10)

        # Right side: prediction result
        right_frame = tk.Frame(main_container, bg=self.bg_color)
        right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        self.result_frame = tk.LabelFrame(
            right_frame,
            text="\uf140  Prediction Result",  # fas fa-bullseye
            font=("FontAwesome", 13, "bold"),
            bg=self.bg_color,
            fg=self.primary_color
        )
        self.result_frame.pack(pady=10, padx=10, fill=tk.BOTH, expand=True)

        self.result_text = tk.Text(
            self.result_frame,
            height=12,
            font=("Courier", 11),
            bg="#FFFDE7",
            fg="#33691E",
            relief=tk.FLAT,
            padx=20,
            pady=15,
            wrap=tk.WORD
        )
        self.result_text.pack(fill=tk.BOTH, padx=10, pady=10)
        self.result_text.insert("1.0", "Enter parameters and click 'PREDICT CROP'...")
        self.result_text.config(state=tk.DISABLED)

    def create_input_row(self, parent, label_text, key, unit, range_val):
        row_frame = tk.Frame(parent, bg="white")
        row_frame.pack(fill=tk.X, padx=20, pady=8)

        tk.Label(row_frame, text=label_text, font=("FontAwesome", 10, "bold"),
                 bg="white", fg=self.primary_color, width=20, anchor="w").pack(side=tk.LEFT, padx=(0, 10))

        entry = tk.Entry(row_frame, font=("Helvetica", 10), width=15, relief=tk.SOLID, bd=1)
        entry.pack(side=tk.LEFT, padx=5)
        self.inputs[key] = entry

        tk.Label(row_frame, text=unit, font=("Helvetica", 9, "italic"),
                 bg="white", fg="#666", width=6).pack(side=tk.LEFT)
        tk.Label(row_frame, text=f"Range: {range_val}", font=("Helvetica", 8),
                 bg="white", fg="#999").pack(side=tk.LEFT, padx=10)

    def create_soil_color_dropdown(self, parent):
        row_frame = tk.Frame(parent, bg="white")
        row_frame.pack(fill=tk.X, padx=20, pady=8)

        tk.Label(row_frame, text="\uf57c  Soil Color", font=("FontAwesome", 10, "bold"),
                 bg="white", fg=self.primary_color, width=20, anchor="w").pack(side=tk.LEFT, padx=(0, 10))

        colors = list(self.feature_encoders['Soilcolor'].classes_)
        dropdown = ttk.Combobox(row_frame, values=colors, font=("Helvetica", 10),
                                width=13, state="readonly")
        dropdown.set(colors[0])
        dropdown.pack(side=tk.LEFT, padx=5)
        self.inputs['Soilcolor'] = dropdown

    def make_prediction(self):
        """Make crop prediction based on user input"""
        try:
            values = {}
            for k, w in self.inputs.items():
                val = w.get().strip()
                if not val:
                    messagebox.showwarning("Missing Input", f"Please enter {k}")
                    return
                if isinstance(w, ttk.Combobox):
                    values[k] = w.get()
                else:
                    values[k] = float(val)

            if 'Soilcolor' in values and 'Soilcolor' in self.feature_encoders:
                values['Soilcolor'] = self.feature_encoders['Soilcolor'].transform([values['Soilcolor']])[0]
            else:
                values['Soilcolor'] = 0

            features = np.array([[values.get('N', 0), values.get('P', 0), values.get('K', 0),
                                  values.get('Ph', 0), values.get('temperature', 0),
                                  values.get('humidity', 0), values.get('rainfall', 0),
                                  values.get('Soilcolor', 0)]])

            expected_features = self.scaler.mean_.shape[0]
            actual_features = features.shape[1]
            if actual_features < expected_features:
                padded = np.zeros((1, expected_features))
                padded[0, :actual_features] = features
                features = padded
            elif actual_features > expected_features:
                features = features[:, :expected_features]

            features_scaled = self.scaler.transform(features)
            prediction = self.model.predict(features_scaled)[0]
            crop = self.target_encoder.inverse_transform([prediction])[0]

            result = f"\uf06c  Recommended Crop: {crop.upper()}"
            if hasattr(self.model, "predict_proba"):
                probs = self.model.predict_proba(features_scaled)[0]
                top_idx = np.argsort(probs)[-3:][::-1]
                top_crops = self.target_encoder.inverse_transform(top_idx)
                top_probs = probs[top_idx] * 100
                result += f"\n\nTop 3 Suggestions:\n1️⃣ {top_crops[0]} — {top_probs[0]:.2f}%\n2️⃣ {top_crops[1]} — {top_probs[1]:.2f}%\n3️⃣ {top_crops[2]} — {top_probs[2]:.2f}%"

            self.result_text.config(state=tk.NORMAL)
            self.result_text.delete("1.0", tk.END)
            self.result_text.insert("1.0", result)
            self.result_text.config(state=tk.DISABLED)

            messagebox.showinfo("✅ Prediction Complete", f"Recommended Crop: {crop.upper()}")

        except Exception as e:
            messagebox.showerror("Prediction Error", f"Error occurred:\n{e}")
            print(f"Error details: {e}")

    def clear_inputs(self):
        for k, w in self.inputs.items():
            if isinstance(w, ttk.Combobox):
                w.set(w['values'][0])
            else:
                w.delete(0, tk.END)
        self.result_text.config(state=tk.NORMAL)
        self.result_text.delete("1.0", tk.END)
        self.result_text.insert("1.0", "Enter parameters and click 'PREDICT CROP'...")
        self.result_text.config(state=tk.DISABLED)


def main():
    root = tk.Tk()
    app = CropPredictionApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
