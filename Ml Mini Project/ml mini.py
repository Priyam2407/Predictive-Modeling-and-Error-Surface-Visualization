import customtkinter as ctk
from tkinter import messagebox
from PIL import Image, ImageTk
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, confusion_matrix
import seaborn as sns

# -----------------------------
# Load and preprocess Titanic dataset
# -----------------------------
data = pd.read_csv("titanic.csv")
data = data.dropna(subset=['Age', 'Fare', 'Sex', 'Pclass', 'Survived'])
data['Sex'] = LabelEncoder().fit_transform(data['Sex'])

X = data[['Pclass', 'Sex', 'Age', 'Fare']]
y = data['Survived']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LogisticRegression(max_iter=200)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)

# -----------------------------
# Modern Tkinter UI setup
# -----------------------------
ctk.set_appearance_mode("light")
ctk.set_default_color_theme("blue")

root = ctk.CTk()
root.title("🚢 Titanic Survival Prediction")
root.geometry("1000x700")

# -----------------------------
# Background Image (Auto Resize)
# -----------------------------
original_bg = Image.open("titanic.jpg").convert("RGBA")
canvas = ctk.CTkCanvas(root, width=1000, height=700, highlightthickness=0)
canvas.pack(fill="both", expand=True)

def update_background(event=None):
    new_width = root.winfo_width()
    new_height = root.winfo_height()
    resized = original_bg.resize((new_width, new_height))
    resized.putalpha(150)
    bg_tk = ImageTk.PhotoImage(resized)
    canvas.bg_img = bg_tk  # prevent garbage collection
    canvas.create_image(0, 0, image=bg_tk, anchor="nw")

root.bind("<Configure>", update_background)

# -----------------------------
# Frames on top of background
# -----------------------------
main_frame = ctk.CTkFrame(canvas, fg_color="white", corner_radius=20)
main_frame.place(relx=0.5, rely=0.5, anchor="center")

header = ctk.CTkLabel(main_frame, text="🚢 Titanic Survival Prediction",
                      font=("Segoe UI", 28, "bold"), text_color="#0077b6")
header.pack(pady=20)

# Input Frame (Card Style)
input_frame = ctk.CTkFrame(main_frame, corner_radius=15, fg_color="#f8f9fa",
                           border_width=2, border_color="#90e0ef")
input_frame.pack(pady=10, padx=30)

fields = ['Pclass (1-3)', 'Sex (0=Female,1=Male)', 'Age', 'Fare']
entries = {}

for i, label in enumerate(fields):
    ctk.CTkLabel(input_frame, text=label, font=("Segoe UI", 13, "bold"),
                 text_color="#03045e").grid(row=i, column=0, padx=20, pady=12, sticky="e")
    e = ctk.CTkEntry(input_frame, width=200, height=35, corner_radius=10, font=("Segoe UI", 12))
    e.grid(row=i, column=1, padx=20, pady=12)
    entries[label] = e

# -----------------------------
# Prediction Function
# -----------------------------
def predict():
    try:
        vals = [float(entries[l].get()) for l in fields]
        vals = np.array(vals).reshape(1, -1)
        pred = model.predict(vals)[0]
        prob = model.predict_proba(vals)[0][1]
        if pred == 1:
            msg = f"✅ Survived!\n\nSurvival Probability: {prob:.2f}"
        else:
            msg = f"❌ Did Not Survive\n\nSurvival Probability: {prob:.2f}"
        messagebox.showinfo("Prediction Result", msg)
    except Exception as ex:
        messagebox.showerror("Error", f"Invalid Input: {ex}")

# -----------------------------
# Graphs Visualization (Labeled)
# -----------------------------
def show_graphs():
    plt.figure(figsize=(12, 9))
    plt.suptitle("Titanic Data Insights", fontsize=18, fontweight='bold', color='#0077b6')

    # Graph 1: Overall Survival Count
    plt.subplot(2, 2, 1)
    data['Survived'].value_counts().plot(kind='bar', color=['salmon', 'skyblue'])
    plt.title('Overall Survival Count', fontsize=12, fontweight='bold')
    plt.xlabel('Survival (0 = No, 1 = Yes)')
    plt.ylabel('Number of Passengers')
    plt.grid(axis='y', linestyle='--', alpha=0.6)
    plt.legend(['Count'])
    for i, v in enumerate(data['Survived'].value_counts()):
        plt.text(i, v + 2, str(v), ha='center', fontweight='bold')

    # Graph 2: Survival Rate by Gender
    plt.subplot(2, 2, 2)
    sns.barplot(x='Sex', y='Survived', data=data, palette='coolwarm')
    plt.title('Survival Rate by Gender', fontsize=12, fontweight='bold')
    plt.xlabel('Gender (0 = Female, 1 = Male)')
    plt.ylabel('Average Survival Rate')
    plt.grid(axis='y', linestyle='--', alpha=0.6)
    gender_rates = data.groupby('Sex')['Survived'].mean()
    for i, v in enumerate(gender_rates):
        plt.text(i, v + 0.02, f"{v:.2f}", ha='center', fontweight='bold')

    # Graph 3: Survival Rate by Passenger Class
    plt.subplot(2, 2, 3)
    sns.barplot(x='Pclass', y='Survived', data=data, palette='viridis')
    plt.title('Survival Rate by Passenger Class', fontsize=12, fontweight='bold')
    plt.xlabel('Passenger Class (1 = 1st, 3 = 3rd)')
    plt.ylabel('Average Survival Rate')
    plt.grid(axis='y', linestyle='--', alpha=0.6)
    pclass_rates = data.groupby('Pclass')['Survived'].mean()
    for i, v in enumerate(pclass_rates):
        plt.text(i, v + 0.02, f"{v:.2f}", ha='center', fontweight='bold')

    # Graph 4: Age vs Fare by Survival
    plt.subplot(2, 2, 4)
    scatter = plt.scatter(data['Age'], data['Fare'], c=data['Survived'], cmap='coolwarm', alpha=0.7)
    plt.xlabel('Age')
    plt.ylabel('Fare')
    plt.title('Age vs Fare by Survival', fontsize=12, fontweight='bold')
    plt.colorbar(scatter, label='Survived (0 = No, 1 = Yes)')
    plt.grid(True, linestyle='--', alpha=0.5)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.show()

# -----------------------------
# Error Surface Visualization + Minima Analysis
# -----------------------------
def visualize_error_surface():
    coef1 = np.linspace(model.coef_[0][0] - 1, model.coef_[0][0] + 1, 40)
    coef2 = np.linspace(model.coef_[0][1] - 1, model.coef_[0][1] + 1, 40)
    C1, C2 = np.meshgrid(coef1, coef2)
    errors = np.zeros_like(C1)

    for i in range(C1.shape[0]):
        for j in range(C1.shape[1]):
            preds = (1 / (1 + np.exp(-(X_test.values @ np.array([[C1[i, j], C2[i, j],
                                                                  model.coef_[0][2], model.coef_[0][3]]]).T
                                         + model.intercept_)))).ravel()
            preds_bin = (preds > 0.5).astype(int)
            errors[i, j] = np.mean(preds_bin != y_test.values)

    # Find minima
    min_idx = np.unravel_index(np.argmin(errors), errors.shape)
    min_coef1, min_coef2 = C1[min_idx], C2[min_idx]
    min_error = errors[min_idx]

    # Plot surface
    fig = plt.figure(figsize=(7, 5))
    ax = fig.add_subplot(111, projection='3d')
    surf = ax.plot_surface(C1, C2, errors, cmap='plasma', alpha=0.8)
    ax.scatter(min_coef1, min_coef2, min_error, color='red', s=60, label='Min Error Point', marker='o')

    ax.set_xlabel('Coef: Pclass', fontweight='bold')
    ax.set_ylabel('Coef: Sex', fontweight='bold')
    ax.set_zlabel('Error Rate', fontweight='bold')
    ax.set_title('Error Surface Visualization with Minima', fontweight='bold', color='#0077b6')
    ax.legend()
    fig.colorbar(surf, ax=ax, shrink=0.5, aspect=10, label='Error Rate')
    plt.show()

    # Display minima info
    messagebox.showinfo("Minima Analysis",
                        f"🔻 Minimum Error Found:\n\n"
                        f"Error Rate: {min_error:.4f}\n"
                        f"Coef (Pclass): {min_coef1:.4f}\n"
                        f"Coef (Sex): {min_coef2:.4f}")

# -----------------------------
# Buttons (Modern Styled)
# -----------------------------
btn_frame = ctk.CTkFrame(main_frame, fg_color="transparent")
btn_frame.pack(pady=25)

ctk.CTkButton(btn_frame, text="🔍 Predict Survival", width=180, height=45,
              fg_color="#0077b6", hover_color="#023e8a", command=predict).grid(row=0, column=0, padx=15)
ctk.CTkButton(btn_frame, text="📊 Show Graphs", width=180, height=45,
              fg_color="#0096c7", hover_color="#0077b6", command=show_graphs).grid(row=0, column=1, padx=15)
ctk.CTkButton(btn_frame, text="🌈 Visualize Error Surface", width=200, height=45,
              fg_color="#00b4d8", hover_color="#0077b6", command=visualize_error_surface).grid(row=0, column=2, padx=15)

# -----------------------------
# Model Info Section
# -----------------------------
info_frame = ctk.CTkFrame(main_frame, fg_color="#f1f9ff", corner_radius=15)
info_frame.pack(pady=15, padx=20, fill="x")

acc_label = ctk.CTkLabel(info_frame,
                         text=f"📈 Model Accuracy: {acc*100:.2f}%",
                         font=("Segoe UI", 16, "bold"),
                         text_color="#007f5f")
acc_label.pack(pady=5)

cm_label = ctk.CTkLabel(info_frame,
                        text=f"Confusion Matrix:\n{cm}",
                        font=("Consolas", 12),
                        text_color="#03045e")
cm_label.pack()

footer = ctk.CTkLabel(main_frame,
                      text="Built with ❤️ using Python, Tkinter & ML",
                      font=("Segoe UI", 10, "italic"),
                      text_color="#6c757d")
footer.pack(side="bottom", pady=10)

root.mainloop()
