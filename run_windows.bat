@echo off
echo AttendAI - Installing dependencies...
pip install opencv-python flask numpy scikit-learn
echo.
echo Starting AttendAI...
python app.py
pause
