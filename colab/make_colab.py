"""
Қалқан — приложение в Google Colab на видеокарте.

Собирает два файла в colab/build/:
  * qalqan_app.zip — всё, что нужно приложению: код демо, детектор, обученный
    LoRA-адаптер (5,9 МБ). Ни корпуса, ни записей звонков в нём нет;
  * qalqan_colab.ipynb — ноутбук: ставит пакеты, запускает приложение
    и открывает его наружу по ссылке (туннели Cloudflare).

    python colab/make_colab.py

Дальше: colab.research.google.com → Файл → Загрузить блокнот → qalqan_colab.ipynb,
Среда выполнения → T4 GPU, «Выполнить всё», на первой ячейке выбрать qalqan_app.zip.
"""

import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUILD = ROOT / "colab" / "build"
FILES = ["demo/app.py", "demo/common.py", "demo/live.py", "demo/live_page.py", "demo/asr_nemo.py",
         "demo/browser_mic.py", "demo/mel_filters_80.npy", "demo/examples.json",
         "src/detector.py", "src/redflags.py"]
MODEL = "models/v31/xlmr-lora-s42"
MODEL_FILES = ["adapter_config.json", "adapter_model.safetensors", "qalqan_meta.json", "README.md"]
# проверенные версии: свежая onnxruntime-gpu собрана под CUDA 13, а в Colab — CUDA 12
PIP = ['streamlit==1.64.0', '"peft>=0.13"', 'faster-whisper==1.2.1', 'websockets']
ORT_GPU = "onnxruntime-gpu==1.23.2"


def cell(kind, src):
    c = {"cell_type": kind, "metadata": {}, "source": src}
    if kind == "code":
        c.update(execution_count=None, outputs=[])
    return c


def lines(text):
    return text.strip("\n").splitlines(keepends=True)


INTRO = """
# Қалқан — приложение на видеокарте Colab

Запускает приложение Қалқан на видеокарте Colab и даёт на него ссылку. Открываете
её в Chrome, на странице **«Живой звонок»** выбираете **«Микрофон в браузере»** — и
звук с вашего микрофона распознаётся и оценивается на видеокарте.

**Шаги**
1. «Среда выполнения → Сменить среду выполнения → **T4 GPU**» → Сохранить.
2. «Среда выполнения → **Выполнить всё**».
3. Первая ячейка покажет кнопку «Выбрать файлы» — выберите **`qalqan_app.zip`**.
4. Подождите 3–5 минут (пакеты и модели ставятся на стороне Colab).
5. Последняя ячейка напечатает ссылку `https://….trycloudflare.com` — откройте её.

Если Colab предложит «Перезапустить сеанс» после установки пакетов — не нажимайте:
приложение запускается отдельным процессом, перезапуск не нужен.

**Кто видит приложение.** Ссылка случайная, но публичная: пока сеанс Colab
работает, открыть приложение может любой, у кого она есть. Звук и текст не
сохраняются. Остановить — «Среда выполнения → Отключиться и удалить среду».
"""

UPLOAD = """
# 1. Код приложения и модель детектора — из архива qalqan_app.zip
import os, zipfile
BASE = '/content'
APP = f'{BASE}/qalqan'
os.chdir(BASE)
if not os.path.exists(f'{APP}/demo/app.py'):
    from google.colab import files
    name = list(files.upload())[0]            # кнопка «Выбрать файлы» → qalqan_app.zip
    zipfile.ZipFile(name).extractall(APP)
print(sorted(os.listdir(APP)))
"""

INSTALL = f"""
# 2. Пакеты (~1–2 мин)
!nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
!pip install -q {' '.join(PIP)}
# faster-whisper ставит onnxruntime для процессора; модели NVIDIA нужна GPU-сборка,
# а две сборки в одном окружении конфликтуют. torchao мешает свежему peft.
!pip uninstall -y -q onnxruntime onnxruntime-gpu torchao
!pip install -q "{ORT_GPU}"
"""

MODELS = """
# 3. Модели заранее, чтобы первая фраза в приложении не ждала загрузки (~1–2 мин)
from huggingface_hub import snapshot_download
snapshot_download('OpenVoiceOS/stt_kk_ru_fastconformer_hybrid_large_onnx',
                  allow_patterns=['model.onnx', 'vocab.txt', 'config.json'])     # NVIDIA kk+ru
snapshot_download('FacebookAI/xlm-roberta-base',
                  allow_patterns=['*.json', '*.model', 'model.safetensors'])       # основа детектора
snapshot_download('mobiuslabsgmbh/faster-whisper-large-v3-turbo')               # Whisper turbo
print('модели готовы')
"""

KK_TURBO = """
# 3б. Необязательно: казахская Whisper turbo (1,6 ГБ + ~2 мин на перевод в CTranslate2).
# На телефонном звуке NVIDIA kk+ru не хуже неё, поэтому по умолчанию выключено.
KAZAKH_TURBO = False
if KAZAKH_TURBO and not os.path.exists(f'{APP}/models/asr/kazakh-turbo-ct2/model.bin'):
    import ctranslate2
    src = snapshot_download('shyngys879/kazakh-whisper-large-v3-turbo')
    ctranslate2.converters.TransformersConverter(
        src, copy_files=['tokenizer.json', 'preprocessor_config.json']).convert(
        f'{APP}/models/asr/kazakh-turbo-ct2', quantization='float16')
    print('казахская модель готова')
"""

START = """
# 4. Запуск приложения и ссылка на него
import glob, re, site, subprocess, time, urllib.request

CF = f'{BASE}/cloudflared'
if not os.path.exists(CF):
    urllib.request.urlretrieve(
        'https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64', CF)
    os.chmod(CF, 0o755)

def tunnel(port, log):
    '''Быстрый туннель Cloudflare: https://<случайное имя>.trycloudflare.com → localhost:port'''
    subprocess.Popen([CF, 'tunnel', '--no-autoupdate', '--url', f'http://localhost:{port}'],
                     stdout=open(log, 'w'), stderr=subprocess.STDOUT)
    for _ in range(60):
        time.sleep(1)
        m = re.search(r'https://[a-z0-9-]+\\.trycloudflare\\.com', open(log).read())
        if m:
            return m.group(0)
    raise RuntimeError('туннель не поднялся, см. ' + log)

subprocess.run(['pkill', '-f', 'cloudflared'], check=False)
subprocess.run(['pkill', '-f', 'streamlit run'], check=False)
app_url = tunnel(8501, f'{BASE}/tunnel_app.log')
audio_url = tunnel(8765, f'{BASE}/tunnel_audio.log')      # звук из браузера → приёмник в приложении

env = dict(os.environ)
env['QALQAN_AUDIO_WS'] = audio_url.replace('https://', 'wss://')
# CTranslate2 (Whisper) ищет cuDNN/cuBLAS в системных путях; в Colab они лежат в pip-пакетах nvidia-*
libs = sorted({d for sp in site.getsitepackages() for d in glob.glob(f'{sp}/nvidia/*/lib')})
env['LD_LIBRARY_PATH'] = ':'.join(libs + [env.get('LD_LIBRARY_PATH', '')])
subprocess.Popen(['streamlit', 'run', 'demo/app.py', '--server.port', '8501', '--server.headless', 'true',
                  '--server.enableCORS', 'false', '--server.enableXsrfProtection', 'false',
                  '--browser.gatherUsageStats', 'false'],
                 cwd=APP, env=env, stdout=open(f'{BASE}/streamlit.log', 'w'),
                 stderr=subprocess.STDOUT)
for _ in range(60):
    time.sleep(1)
    try:
        if urllib.request.urlopen('http://localhost:8501/_stcore/health', timeout=2).read() == b'ok':
            break
    except Exception:
        pass
print('Приложение запущено. Откройте в Chrome:\\n\\n    ', app_url,
      '\\n\\nСтраница «Живой звонок» → «Микрофон в браузере» → «🎙 Включить микрофон» → «▶ Старт».',
      '\\nПервое открытие — до минуты: загружается детектор.')
"""

LOGS = """
# Если что-то не так — журнал приложения
!tail -n 40 {BASE}/streamlit.log
"""


def notebook():
    return {"cells": [cell("markdown", lines(INTRO)), cell("code", lines(UPLOAD)), cell("code", lines(INSTALL)),
                      cell("code", lines(MODELS)), cell("code", lines(KK_TURBO)), cell("code", lines(START)),
                      cell("code", lines(LOGS))],
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                         "language_info": {"name": "python"}, "accelerator": "GPU",
                         "colab": {"provenance": [], "gpuType": "T4"}},
            "nbformat": 4, "nbformat_minor": 4}


def main():
    BUILD.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(BUILD / "qalqan_app.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for f in FILES:
            z.write(ROOT / f, f)
        for f in MODEL_FILES:
            z.write(ROOT / MODEL / f, f"{MODEL}/{f}")
        # тема оформления: Streamlit ищет .streamlit/ в папке, откуда запущен
        z.write(ROOT / "demo" / ".streamlit" / "config.toml", ".streamlit/config.toml")
    json.dump(notebook(), open(BUILD / "qalqan_colab.ipynb", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    size = (BUILD / "qalqan_app.zip").stat().st_size / 1e6
    print(f"собрано → {BUILD}: qalqan_app.zip ({size:.1f} МБ), qalqan_colab.ipynb")


if __name__ == "__main__":
    main()
