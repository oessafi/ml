# Fashion MNIST Image Classification

This project includes a trained neural network model for Fashion MNIST image classification, plus a Streamlit web application for deploying the model.

## Project Structure

```
classificationdesimages/
├── train_fashion_mnist.py      # Script to train and save the model
├── main.py                      # Streamlit web application
├── requirements.txt             # Python dependencies
├── README.md                    # This file
├── model/
│   └── fashion_mnist_model.h5  # Pre-trained model (10 epochs, ~88% accuracy)
├── assets/                      # Sample images for testing
└── [PNG images from training]   # Generated plots and predictions
```

## Quick Start: Running the Streamlit App

### 1. Activate the Virtual Environment (Windows PowerShell)

```powershell
# Navigate to the project folder
cd "C:\Users\Latitude\Desktop\classificationdesimages"

# Activate the virtual environment
.\.venv\Scripts\Activate.ps1

# If PowerShell blocks the script, run:
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

### 2. Install Dependencies (First Time Only)

```powershell
pip install -r requirements.txt
```

### 3. Run the Streamlit App

```powershell
streamlit run main.py
```

The app will open in your default browser at `http://localhost:8501`.

## Using the Web Application

The Streamlit app has three tabs:

### 📤 Upload Image Tab
- Upload any image file (JPEG, PNG, GIF, BMP)
- Images are automatically resized to 28×28 pixels and converted to grayscale
- Click "Classify Image" to get predictions
- View confidence scores for all 10 clothing classes

### 📷 Example Images Tab
- Browse real test images from the Fashion MNIST dataset
- See instant predictions with confidence scores
- Toggle between correct and incorrect predictions

### ℹ️ About Tab
- Learn about the model architecture
- See the list of 10 clothing classes
- Read technical details about preprocessing

## Model Information

- **Training Script:** `train_fashion_mnist.py`
- **Model Format:** HDF5 (.h5)
- **Architecture:** Artificial Neural Network (ANN)
- **Input Size:** 28×28 grayscale images
- **Output Classes:** 10 (T-shirt, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag, Ankle boot)
- **Accuracy:** ~88% on test set
- **Training:** 10 epochs

## Training the Model

To retrain the model or train with different hyperparameters:

```powershell
# Quick test (1 epoch)
python train_fashion_mnist.py --nogui --epochs 1

# Full training (10 epochs, with plots saved)
python train_fashion_mnist.py --nogui --epochs 10

# Interactive mode (shows plots, slower)
python train_fashion_mnist.py --epochs 10
```

### Training Flags

- `--nogui` : Run headless and save plots instead of displaying them
- `--epochs N` : Train for N epochs (default: 10)

## Dependencies

All dependencies are listed in `requirements.txt`:
- **streamlit** - Web framework
- **tensorflow** - Deep learning
- **pillow** - Image processing
- **numpy** - Numerical computing
- **matplotlib** - Plotting

## Troubleshooting

### PowerShell execution policy error
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

### Port 8501 already in use
```powershell
streamlit run main.py --server.port 8502
```

### Model file not found
Ensure `model/fashion_mnist_model.h5` exists. If not, run:
```powershell
python train_fashion_mnist.py --nogui --epochs 10
```

## Future Improvements

- Add ConvNet model option for better accuracy
- Support batch predictions
- Add model comparison dashboard
- Deploy to Streamlit Cloud
- Add image augmentation options
