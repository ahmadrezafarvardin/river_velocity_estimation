# River Velocity Estimation

> Automated river flow velocity measurement using RAFT deep learning and classical PIV methods.

## Overview

This project estimates river surface velocities from video footage using a hybrid approach:
- **RAFT** (pre-trained CNN) for unseeded/thermal videos
- **OpenPIV** (cross-correlation) for seeded flows  
- **Cross-validation** calibration for different camera setups

**Performance:** R² = 0.77 | MAE = 0.36 m/s on 22 real-world videos

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run pipeline
python main.py --data-dir Dataset --max-frames 100

# Results saved to results/
```

## Project Structure

```
├── config.py          # Settings & FPS corrections
├── data.py            # Video dataset loader
├── model.py           # RAFT + OpenPIV estimators
├── utils.py           # Preprocessing, calibration, evaluation
├── main.py            # Pipeline orchestrator
└── notebooks/         # Google Colab notebook
```

## Results

| Metric | Value |
|--------|-------|
| R² Score | 0.77 |
| MAE | 0.36 m/s |
| RMSE | 0.58 m/s |
| Videos | 22 |

## Configuration

Edit `config.py`:
```python
TARGET_RESOLUTION = (1280, 720)  # Video resize
MAX_FRAMES_PER_VIDEO = 100       # Frames to process
FPS_OVERRIDES = {...}            # Correct metadata errors
```
## Acknowledgments

- [RAFT](https://github.com/princeton-vl/RAFT) - Princeton Vision Group
- [OpenPIV](https://www.openpiv.net/) - Open-source PIV community

## 📄 License

MIT License - see [LICENSE](LICENSE)

---
