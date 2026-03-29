# MedTech Circle Cropper 2.0

A modernized, decoupled version of the Doctor's Bulk Microscope Cropper, now featuring a high-performance **FastAPI** backend and a robust **React Native (Expo)** mobile application frontend.

---

## 🏗 Directory Structure

- `/backend` - The Python FastAPI server for processing images via OpenCV and NumPy.
- `/frontend` - The React Native (Expo) frontend for the premium SaaS mobile experience.

---

## 🚀 Getting Started

### 1. Launch the Backend
Open a terminal and run the backend startup script in the root directory:
```bash
> run_backend.bat
```
*(This sets up the virtual environment, installs dependencies, and runs Uvicorn on port 8000)*

### 2. Launch the Frontend
Open a new terminal and start Expo:
```bash
> run_frontend.bat
```
Scan the QR code with the **Expo Go** app on your phone.
*(Ensure your phone is connected to the same Wi-Fi network as your computer so it can reach the local API).*

---

## 📦 Building an APK (Android)

To convert this React Native codebase into an installable `.apk` file:

1. Create a free account at [expo.dev](https://expo.dev).
2. Install EAS CLI globally if you haven't already:
   ```bash
   npm install -g eas-cli
   ```
3. Log in to your Expo account:
   ```bash
   eas login
   ```
4. Build the APK inside the `frontend/` folder:
   ```bash
   cd frontend
   eas build -p android --profile preview
   ```
5. Follow the link provided in your terminal once the build finishes to download your `.apk`.