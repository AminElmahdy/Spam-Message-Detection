"""Simple Tkinter GUI for the trained Spam/Ham classifier."""
from pathlib import Path
import tkinter as tk
from tkinter import messagebox
import joblib

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "spam_classifier.joblib"


class SpamDetectorApp:
    def __init__(self, window, model):
        self.model = model
        self.window = window
        window.title("Spam Message Detector")
        window.geometry("680x500")
        window.minsize(560, 420)
        window.configure(padx=24, pady=22)

        tk.Label(
            window, text="Spam Message Detector",
            font=("Arial", 21, "bold")
        ).pack(pady=(5, 8))

        tk.Label(
            window,
            text="Enter a message below and let the machine-learning model classify it.",
            font=("Arial", 10), wraplength=600
        ).pack(pady=(0, 18))

        tk.Label(window, text="Your message:", font=("Arial", 11, "bold")).pack(anchor="w")
        self.message_box = tk.Text(
            window, height=8, wrap="word", font=("Arial", 11),
            relief="solid", borderwidth=1
        )
        self.message_box.pack(fill="both", expand=True, pady=(7, 14))

        buttons = tk.Frame(window)
        buttons.pack()
        tk.Button(
            buttons, text="Classify Message", command=self.classify,
            font=("Arial", 11, "bold"), padx=18, pady=8
        ).pack(side="left", padx=6)
        tk.Button(
            buttons, text="Clear", command=self.clear,
            font=("Arial", 11), padx=18, pady=8
        ).pack(side="left", padx=6)

        self.result = tk.Label(
            window, text="Result will appear here",
            font=("Arial", 15, "bold"), pady=18
        )
        self.result.pack()

        tk.Label(
            window, text="Educational demo: predictions are not guaranteed to be correct.",
            font=("Arial", 9), fg="gray"
        ).pack(pady=(5, 0))

    def classify(self):
        message = self.message_box.get("1.0", "end").strip()
        if not message:
            messagebox.showwarning("Empty message", "Please enter a message first.")
            return

        prediction = self.model.predict([message])[0]
        if prediction == "spam":
            self.result.config(
                text="SPAM — This message may be unwanted.",
                fg="#b42318"
            )
        else:
            self.result.config(
                text="HAM — This message looks like a normal message.",
                fg="#18794e"
            )

    def clear(self):
        self.message_box.delete("1.0", "end")
        self.result.config(text="Result will appear here", fg="black")


def main():
    if not MODEL_PATH.exists():
        messagebox.showerror(
            "Model not found",
            "Please run train.py first to download the dataset and train the model."
        )
        return
    model = joblib.load(MODEL_PATH)
    window = tk.Tk()
    SpamDetectorApp(window, model)
    window.mainloop()


if __name__ == "__main__":
    main()
