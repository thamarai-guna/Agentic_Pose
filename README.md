# AgenticPose Project

A real-time posture coaching prototype using MediaPipe pose landmarks and a trained scikit-learn model.

## What this project does

- Trains a posture classifier from angle-based features in `final_dataset.csv`
- Saves the trained model as `posture_model.pkl`
- Runs a webcam app that estimates joint angles and gives live posture feedback
- Recommends an exercise from injury profile and tracks reps and sets
- Applies safety hard-stop rules and voice guidance with cooldown
- Logs session events and agent decisions as JSONL files
- Provides a Streamlit UI for setup and progress dashboard

## Project files

- `app.py`: Live webcam posture coach
- `model_train.py`: Training + evaluation script
- `predict.py`: Offline prediction demo
- `streamlit_app.py`: Streamlit UI for setup and logs dashboard
- `session_dashboard.py`: CLI summary for session logs
- `check_env.py`: Prints Python executable details
- `final_dataset.csv`: Training data

## Run status (checked now)

Running `python app.py` currently fails on this machine with:

- `AttributeError: module 'mediapipe' has no attribute 'solutions'`

Also observed:

- scikit-learn model version warning (`posture_model.pkl` was saved with sklearn 1.7.2 and loaded with 1.8.0)

## Recommended environment

Use Python **3.11** (recommended) for best MediaPipe compatibility.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install numpy pandas joblib opencv-python mediapipe==0.10.14 scikit-learn==1.7.2 xgboost matplotlib seaborn streamlit pyttsx3
```

If MediaPipe still has no `solutions` attribute, try reinstalling it cleanly:

```powershell
pip uninstall -y mediapipe
pip install mediapipe==0.10.14
```

## How to run

1. Check interpreter details:

```powershell
python check_env.py
```

2. Train and save model:

```powershell
python model_train.py
```

3. Test prediction script:

```powershell
python predict.py
```

4. Run webcam application:

```powershell
.\.venv\Scripts\python.exe -u app.py
```

5. Run CLI session log summary:

```powershell
.\.venv\Scripts\python.exe session_dashboard.py
```

6. Run Streamlit UI:

```powershell
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

## One-click run on another Windows 11 laptop

Use this for ZIP sharing to a friend.

### Recommended lightweight sharing (small ZIP)

1. Double-click `Create_Shareable_Zip.bat`.
2. Send the generated ZIP from `dist/AgenticPose_Win11_OneClick.zip`.
2. Friend unzips the folder.
3. Friend double-clicks `OneClick_Run_AgenticPose.bat`.

What the launcher does automatically:

- Detects Python 3.11+
- Installs Python 3.11 via winget if missing
- Creates `.venv`
- Installs pinned dependencies from `requirements.txt`
- Starts Streamlit app at `http://localhost:8501`

### Optional offline sharing (no internet on friend laptop)

1. On your machine, run `Prepare_Offline_Wheels.bat`.
2. Then run `Create_Shareable_Zip.bat`.
3. Share the ZIP. It now includes `offline_wheels`.
4. Friend runs `OneClick_Run_AgenticPose.bat`; it auto-installs from local wheels.

Optional direct camera mode:

- Double-click `OneClick_Run_CameraCoach.bat` (after first launcher run)

## Notes

- Press `Esc` to close the webcam window in `app.py`.
- Ensure your camera is not occupied by another app.
- If you retrain the model under a different sklearn version, regenerate `posture_model.pkl` in that same environment to avoid version mismatch warnings.
- Voice phrases can be edited in `coach/voice_phrases.json` without changing code.
- Session and decision logs are saved in `logs/session_*.jsonl`.
- First run on a new laptop requires internet access to install dependencies.
- If `offline_wheels` exists, installer works without internet.

Author
Thamaraiselvi G
Co-author
Tagorepriyan S P
