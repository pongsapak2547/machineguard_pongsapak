"""Copy the files the web app needs into ./hf-space for a Hugging Face Docker Space,
then zip it as xenu-hf-space.zip.

    python deploy_space.py [path/to/models]
"""
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEST = ROOT / "hf-space"
models = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "models"

DEST.mkdir(exist_ok=True)
for sub in ("app", "src", "models", "data"):
    shutil.rmtree(DEST / sub, ignore_errors=True)

ignore = shutil.ignore_patterns("__pycache__", "*.pyc")
shutil.copytree(ROOT / "app", DEST / "app", ignore=ignore)
(DEST / "src").mkdir()
for f in ("__init__.py", "data.py", "model.py", "rules.py", "shapley.py"):
    shutil.copy2(ROOT / "src" / f, DEST / "src" / f)
(DEST / "models").mkdir()
for f in ("model.pt", "scaler.joblib", "model_meta.json", "summary.json", "analysis.json"):
    if (models / f).exists():
        shutil.copy2(models / f, DEST / "models" / f)
(DEST / "data").mkdir()
shutil.copy2(ROOT / "data" / "ai4i2020.csv", DEST / "data" / "ai4i2020.csv")

(DEST / "Dockerfile").write_text("""FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PORT=7860

RUN useradd -m -u 1000 user
WORKDIR /home/user/app

COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu \\
 && pip install --no-cache-dir -r requirements.txt

COPY --chown=user . .
USER user

EXPOSE 7860
CMD ["gunicorn", "--bind", "0.0.0.0:7860", "--workers", "1", "--threads", "4", "--timeout", "120", "app.app:app"]
""", encoding="utf-8")
(DEST / "requirements.txt").write_text(
    "flask==3.1.3\ngunicorn==23.0.0\nnumpy==2.4.6\npandas==3.1.1\nscikit-learn==1.9.1\njoblib==1.6.0\n", encoding="utf-8")
(DEST / ".dockerignore").write_text("__pycache__/\n*.pyc\n", encoding="utf-8")
(DEST / "README.md").write_text("""---
title: Xenu Machine Guard
emoji: 🏭
colorFrom: blue
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
---

# Xenu Machine Guard

ระบบแจ้งเตือนเครื่องจักรก่อนเสีย: MLP (PyTorch) ที่เทรนบนข้อมูล AI4I 2020 Predictive Maintenance
CS461 Final Project · กลุ่ม Xenu

Dataset: S. Matzka, "Explainable Artificial Intelligence for Predictive Maintenance Applications", AI4I 2020 (UCI Machine Learning Repository, CC BY 4.0)
""", encoding="utf-8")

zip_path = shutil.make_archive(str(ROOT / "xenu-hf-space"), "zip", DEST)
for p in sorted(DEST.rglob("*")):
    if p.is_file():
        print(f"{p.relative_to(DEST).as_posix():40s} {p.stat().st_size:>9,d} bytes")
print("zip:", zip_path)
