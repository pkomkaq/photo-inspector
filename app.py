"""Local web app for the 'Что на фото?' lab."""
import argparse
from io import BytesIO

from flask import Flask, jsonify, render_template, request
from PIL import Image, ImageOps, UnidentifiedImageError
from werkzeug.exceptions import RequestEntityTooLarge

from models import VisionModels

MAX_FILE = 8 * 1024 * 1024
MAX_PIXELS = 24_000_000
Image.MAX_IMAGE_PIXELS = MAX_PIXELS


def read_image(raw):
    if len(raw) > MAX_FILE:
        raise ValueError("Размер фото не должен превышать 8 МБ.")
    try:
        with Image.open(BytesIO(raw), formats=["JPEG", "PNG", "WEBP"]) as img:
            if img.width * img.height > MAX_PIXELS:
                raise ValueError("Разрешение фото не должно превышать 24 мегапикселя.")
            return ImageOps.exif_transpose(img).convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError("Не удалось открыть фото. Используйте JPG, PNG или WebP до 24 мегапикселей.") from exc


def create_app(engine=None):
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = MAX_FILE + 256 * 1024
    vision = VisionModels() if engine is None else engine

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.errorhandler(RequestEntityTooLarge)
    def too_large(_error):
        return jsonify(error="Размер фото не должен превышать 8 МБ."), 413

    @app.post("/api/analyze")
    def analyze():
        try:
            upload = request.files.get("image")
            if upload is None:
                return jsonify(error="Выберите фото."), 400
            image = read_image(upload.read(MAX_FILE + 1))
        except ValueError as exc:
            return jsonify(error=str(exc)), 400
        try:
            return jsonify(label=vision.classify(image))
        except Exception:
            app.logger.exception("Model inference failed")
            return jsonify(error="Не удалось запустить модели. Проверьте соединение с Hugging Face и журнал в терминале."), 503

    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--download", action="store_true", help="Download and check both models, then exit.")
    args = parser.parse_args()
    engine = VisionModels()
    if args.download:
        engine.warmup()
        print("BLIP and CLIP are ready.")
        return
    from waitress import serve
    print(f"Откройте http://127.0.0.1:{args.port}", flush=True)
    serve(create_app(engine), host="127.0.0.1", port=args.port, threads=2)


if __name__ == "__main__":
    main()
