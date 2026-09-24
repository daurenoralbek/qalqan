"""
Қалқан — ноутбук для замера распознавания речи на видеокарте (Kaggle или Colab).

Ноутбук самодостаточен: код замера вшит в него, модели и эталон FLEURS
скачиваются на машине с GPU. С вашего компьютера уходит только код — записи
звонков и корпус не нужны.

    python kaggle/make_asr_bench.py           # → kaggle/build/asr-bench/
    python kaggle/make_asr_bench.py --push    # + запустить на Kaggle (нужен ~/.kaggle/kaggle.json)
    kaggle kernels output <user>/qalqan-asr-gpu-bench -p kaggle/output_asr_gpu

Colab: File → Upload notebook → kaggle/build/asr-bench/qalqan-asr-gpu-bench.ipynb,
Runtime → Change runtime type → T4 GPU, Run all.
"""

import argparse
import json
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
BUILD = HERE / "build" / "asr-bench"
KNAME = "qalqan-asr-gpu-bench"


def cell(kind, src):
    c = {"cell_type": kind, "metadata": {}, "source": src}
    if kind == "code":
        c.update(execution_count=None, outputs=[])
    return c


def notebook():
    script = (HERE / "asr_gpu_bench.py").read_text(encoding="utf-8")
    return {"cells": [
        cell("markdown", [
            "# Қалқан — распознавание речи и детектор на видеокарте\n",
            "\n",
            "Какие модели распознавания успевают в живом звонке, если вынести их на сервер с GPU, ",
            "и насколько они точнее модели, работающей на процессоре ноутбука. ",
            "Эталон — FLEURS (CC-BY-4.0), 40 казахских и 40 русских фраз, в студийном качестве ",
            "и через модель телефонного канала.\n",
            "\n",
            "**Перед запуском:** Colab — «Среда выполнения → Сменить среду выполнения → T4 GPU»; ",
            "Kaggle — справа Accelerator **GPU T4**, Internet **On**. Затем «Выполнить всё» (Run all). ",
            "Около 15 минут, в основном — скачивание моделей (~8 ГБ, на стороне Colab/Kaggle).\n",
            "\n",
            "Если Colab предложит «Перезапустить сеанс» после установки пакетов — можно не нажимать: ",
            "замер идёт отдельным процессом.",
        ]),
        cell("code", [
            "!nvidia-smi --query-gpu=name,memory.total --format=csv\n",
            "!pip install -q faster-whisper \"peft>=0.13\"\n",
            "# faster-whisper тянет onnxruntime для процессора; для модели NVIDIA нужна GPU-сборка,\n",
            "# а две сборки в одном окружении конфликтуют. torchao мешает свежему peft.\n",
            "!pip uninstall -y -q onnxruntime onnxruntime-gpu torchao\n",
            "# onnxruntime-gpu ≥ 1.24 собрана под CUDA 13, в образах Kaggle/Colab — CUDA 12:\n",
            "# свежая версия молча уходит на процессор\n",
            "!pip install -q \"onnxruntime-gpu==1.23.2\" || pip install -q \"onnxruntime-gpu==1.22.0\"",
        ]),
        cell("code", ["%%writefile asr_gpu_bench.py\n"] + script.splitlines(keepends=True)),
        cell("code", [
            "import glob, os, site\n",
            "# CTranslate2 ищет cuDNN/cuBLAS в системных путях; в образах Kaggle/Colab\n",
            "# нужные версии лежат в pip-пакетах nvidia-*\n",
            "libs = sorted({d for sp in site.getsitepackages() for d in glob.glob(f'{sp}/nvidia/*/lib')})\n",
            "os.environ['LD_LIBRARY_PATH'] = ':'.join(libs + [os.environ.get('LD_LIBRARY_PATH', '')])\n",
            "!python asr_gpu_bench.py --n 40 --out asr_gpu_bench.json",
        ]),
        cell("markdown", [
            "## Необязательно: своя запись\n",
            "\n",
            "Запишите фразу на телефон (диктофон или голосовое в WhatsApp/Telegram, 3–15 секунд), ",
            "перенесите файл на компьютер и запустите ячейку ниже — появится кнопка «Выбрать файлы». ",
            "Каждая модель напечатает, что услышала и за сколько секунд. ",
            "Язык записи для Whisper — в строке `LANG` (`kk` или `ru`); модели NVIDIA язык не нужен.\n",
            "\n",
            "Работает в Colab. На Kaggle файл загружается через Add Input → Upload, ",
            "а путь к нему нужно вписать в `path` вручную.",
        ]),
        cell("code", [
            "import os\n",
            "LANG = 'kk'   # или 'ru'\n",
            "try:\n",
            "    from google.colab import files\n",
            "    path = list(files.upload())[0]\n",
            "except ImportError:\n",
            "    path = '/kaggle/input/<ваш-датасет>/<файл>'   # Kaggle: впишите путь\n",
            "if os.path.exists(path):\n",
            "    !python asr_gpu_bench.py --file \"{path}\" --lang {LANG}\n",
            "else:\n",
            "    print('Файл не найден — пропускаю:', path)",
        ]),
    ],
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                     "language_info": {"name": "python"}, "accelerator": "GPU"},
        "nbformat": 4, "nbformat_minor": 4}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--push", action="store_true")
    ap.add_argument("--accelerator", default="NvidiaTeslaT4")
    args = ap.parse_args()
    user = json.load(open(Path.home() / ".kaggle" / "kaggle.json"))["username"]
    BUILD.mkdir(parents=True, exist_ok=True)
    json.dump(notebook(), open(BUILD / f"{KNAME}.ipynb", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    json.dump({"id": f"{user}/{KNAME}", "title": KNAME, "code_file": f"{KNAME}.ipynb",
               "language": "python", "kernel_type": "notebook", "is_private": True,
               "enable_gpu": True, "enable_internet": True, "machine_shape": args.accelerator,
               "dataset_sources": [], "competition_sources": [], "kernel_sources": []},
              open(BUILD / "kernel-metadata.json", "w"), indent=2)
    print("собрано →", BUILD)
    if args.push:
        # CLI Kaggle на Windows падает на путях со слэшами в -p — запускаем из самой папки
        subprocess.run(["kaggle", "kernels", "push", "-p", "."], check=True, cwd=BUILD)
        print(f"запущено: https://www.kaggle.com/code/{user}/{KNAME}")


if __name__ == "__main__":
    main()
