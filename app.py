import os
import uuid
from pathlib import Path

from flask import Flask, flash, redirect, render_template, request, send_from_directory, url_for
from werkzeug.utils import secure_filename

from masking import ensure_model, mask_image_bytes

BASE_DIR = Path(__file__).resolve().parent
MASKED_DIR = BASE_DIR / "masked"
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
MAX_CONTENT_LENGTH = 15 * 1024 * 1024  # 15MB

app = Flask(__name__)
app.config["SECRET_KEY"] = os.environ.get("SECRET_KEY", "dev-masking-key")
app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH

MASKED_DIR.mkdir(exist_ok=True)
ensure_model()


def allowed_file(filename: str) -> bool:
    return Path(filename).suffix.lower() in ALLOWED_EXTENSIONS


@app.get("/")
def index():
    files = sorted(MASKED_DIR.glob("*.jpg"), key=lambda p: p.stat().st_mtime, reverse=True)
    return render_template("index.html", files=[f.name for f in files[:20]])


@app.post("/upload")
def upload():
    file = request.files.get("photo")
    if file is None or file.filename == "":
        flash("이미지를 선택해 주세요.")
        return redirect(url_for("index"))

    filename = secure_filename(file.filename)
    if not allowed_file(filename):
        flash("지원 형식: jpg, jpeg, png, webp, bmp")
        return redirect(url_for("index"))

    # 원본은 메모리에서만 읽고 디스크에 저장하지 않는다.
    original_bytes = file.read()
    if not original_bytes:
        flash("빈 파일입니다.")
        return redirect(url_for("index"))

    try:
        masked_bytes, face_count = mask_image_bytes(original_bytes)
    except ValueError as exc:
        flash(str(exc))
        return redirect(url_for("index"))

    saved_name = f"{uuid.uuid4().hex}.jpg"
    save_path = MASKED_DIR / saved_name
    save_path.write_bytes(masked_bytes)

    flash(f"저장 완료 (마스킹 얼굴 {face_count}개). 원본은 저장되지 않았습니다.")
    return redirect(url_for("index", saved=saved_name))


@app.get("/masked/<path:filename>")
def masked_file(filename):
    return send_from_directory(MASKED_DIR, filename)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
