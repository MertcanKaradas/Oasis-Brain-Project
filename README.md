# Oasis Brain Project 🧠

This project was developed to train and analyze 3D Deep Learning models using the **OASIS** (Open Access Series of Imaging Studies) brain MRI dataset.

The project is designed to extract meaningful data from brain scans, process patient demographic information, and achieve high-performance results with a highly detailed 3D neural network architecture.

## 📂 Project Structure & Files

*   **`oasis_preprocessing.py`**: Performs preprocessing steps such as cropping, resizing, normalization, and filtering to make the raw 3D MRI scans suitable for the model.
*   **`split_dataset.py`**: Splits the preprocessed dataset evenly into training, validation, and testing sets.
*   **`train_heavy_3d.py`**: Trains an advanced, heavy 3D Convolutional Neural Network (CNN) model on the MRI scans. It automatically saves the best-performing model weights during training.
*   **`thesis_visualizations.py`**: Evaluates the model's performance on the test set and plots necessary charts for academic theses/reports, such as ROC Curves, PR (Precision-Recall) Curves, and Confusion Matrices.
*   **`oasis_longitudinal_demographics-8d83e569fa2e2d30.xlsx`**: A demographic dataset containing patient information such as age, gender, and disease progression level (CDR, etc.).

---

## 🔗 Dataset and Model Weights

To fully run the project or directly review the results, please follow the instructions below:

### 1. Trained Model Weights (`best_heavy_3d.pth` - Google Drive)
This file (`approx. 132 MB`) contains the **best-performing weight parameters** achieved after hours of training. To bypass GitHub's file size limits (100 MB), this file is hosted externally on **Google Drive**.

**Why is it needed?** This file allows anyone testing the code on their local machine to skip the computationally expensive and time-consuming training process. By using this weight file directly, you can run `thesis_visualizations.py` and instantly plot the performance metrics.

👉 **Download the Model File:** [https://drive.google.com/file/d/13oAxR7aPVbAU2Pyd-uX6Deyfe36_0u8G/view?usp=sharing]

*(Note: After downloading `best_heavy_3d.pth`, you must place it directly in the root directory alongside the Python scripts).*

### 2. OASIS MRI Dataset
If you wish to train the model from scratch or perform custom preprocessing tests on the 3D images, you will need the original OASIS MRI scans. These should be obtained from the official OASIS brain database or platforms like Kaggle.

👉 **Download the Dataset:** [https://sites.wustl.edu/oasisbrains/home/oasis-2/]

*(Note: After downloading and extracting the dataset, place the corresponding `OAS2...` folders directly into the root directory of the project).*

---

## 🚀 Setup & Execution

1.  First, ensure you have the required Python libraries installed on your system:
    ```bash
    pip install torch torchvision numpy pandas matplotlib scikit-learn
    ```
2.  If you downloaded the dataset and want to prepare the data from scratch, start the preprocessing step:
    ```bash
    python oasis_preprocessing.py
    ```
3.  To split the processed data into Train/Validation/Test sets:
    ```bash
    python split_dataset.py
    ```
4.  **(Optional)** If you want to train the model from scratch instead of using the pre-trained weights:
    ```bash
    python train_heavy_3d.py
    ```
5.  To analyze the performance and plot graphs for your thesis using the pre-trained model (`best_heavy_3d.pth`):
    ```bash
    python thesis_visualizations.py
    ```

---
**Developer:** Mertcan Karadas
