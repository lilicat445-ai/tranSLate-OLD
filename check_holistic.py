cat << 'EOF' > check_holistic.py
import mediapipe as mp
from mediapipe.tasks.vision import HolisticLandmarkerResult

print("MediaPipe version:", getattr(mp, "__version__", "unknown"))
print("Result attributes:", [a for a in dir(HolisticLandmarkerResult) if not a.startswith("_")])
EOF
python check_holistic.py