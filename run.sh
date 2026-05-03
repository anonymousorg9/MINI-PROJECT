#!/bin/bash
echo "============================================"
echo "  AttendAI — Starting up..."
echo "============================================"
pip install opencv-python flask numpy scikit-learn -q
python3 app.py
