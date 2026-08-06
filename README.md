# 视频数据集预处理

本项目把视频数据集处理为人脸对齐视频、68 点 landmark，以及可选的 FunASR 句子级切片。原始输入只读，所有结果写入独立的输出目录。标签和数据集划分不属于本项目。

## 处理流程

```text
输入视频
  ├─ dlib + OpenCV -> 112x112 人脸对齐视频 + 每帧 68 点 landmark
  └─ --split       -> FunASR 转写 -> 句子时间 -> 视频、音频、landmark 切片
```

项目内唯一的语音识别实现是 FunASR：

- ASR 模型：`video_pre/models/Fun-ASR-Nano-2512`
- VAD 模型：`video_pre/models/fsmn-vad`
- 语音识别入口：`sentence_level_split_funasr.py`

当前实现只支持项目内置的 FunASR 模型，不支持切换到其他 ASR 模型。

## 获取代码和模型

拉取代码：

```bash
git clone https://github.com/MILab-Mental/preprocess.git
cd preprocess
```

安装 `huggingface_hub` 后，下载 FunASR 和 FSMN-VAD 模型到项目约定目录：

```bash
pip install -U huggingface_hub

hf download FunAudioLLM/Fun-ASR-Nano-2512 \
  --local-dir ./video_pre/models/Fun-ASR-Nano-2512/

hf download funasr/fsmn-vad \
  --local-dir ./video_pre/models/fsmn-vad/
```

如果 Hugging Face 访问受限，可以先配置镜像或登录凭据：

```bash
hf auth login
```

模型权重体积较大，下载完成后请确认以下两个目录存在：

```text
./video_pre/models/Fun-ASR-Nano-2512/
./video_pre/models/fsmn-vad/
```

模型文件已加入 `.gitignore`，不会被提交到本项目仓库。

## 目录结构

```text
preprocess/
├── process_video_data_robust.py   # Robust 单个视频人脸处理
├── process_video_dataset_robust.py # Robust 递归、并行数据集入口
├── sentence_level_split_funasr.py # FunASR 句子级切分
├── process_video_dataset_robust.sh # Robust 批处理示例脚本
├── video_pre/models/              # 人脸模型、FunASR 模型、FSMN-VAD
└── audio_pre/README.md            # 音频切分说明
```

## 环境准备

系统需要 `ffmpeg` 和 `ffprobe`。Python 依赖至少包括：

```bash
pip install numpy opencv-python dlib torch funasr
```

FunASR 的本地模型文件已经放在 `video_pre/models/`。如果部署时不携带模型目录，需要将模型放到同样的路径，或修改 `sentence_level_split_funasr.py` 中的固定模型路径。默认设备是 CUDA；没有 GPU 时使用 `--asr-device cpu` 或 `--device cpu`。

## 处理完整视频

```bash
python process_video_dataset_robust.py \
  --input /path/to/raw_dataset \
  --output /path/to/processed_dataset \
  --workers 8
```

输入会递归扫描 `mp4/avi/mkv/mov/webm/flv/mpg/mpeg/m4v/ts/vob` 文件，并保持相对目录结构。默认输出：

```text
processed_dataset/
├── video.list
├── videos/<相对路径>.mp4
├── landmark/<相对路径>.pkl
├── fail_videos/<相对路径>       # 处理失败的原视频副本
└── logs/
    ├── <相对路径>.log
    └── failed.tsv             # 存在失败项时生成
```

处理失败的视频会复制到 `fail_videos/`，并保留输入目录中的相对路径和原始扩展名；输入目录本身不会被修改。

已有视频和 landmark 会自动跳过；使用 `--force` 重做。`--limit N` 可先处理前 N 个视频，`--include-hidden` 会包含隐藏目录。

单个视频也可以直接处理：

```bash
python process_video_data_robust.py \
  --input /path/to/video.mp4 \
  --output /path/to/processed_video
```

Robust 单视频流程默认使用两遍模式，以保留完整序列的 landmark 插值和平滑；需要降低解码开销时可以使用 `--one-pass`：

```bash
python process_video_data_robust.py \
  --input /path/to/video.mp4 --output ./processed_video \
  --profile
```

Robust 模式会在多个旋转角度尝试人脸检测，并对检测结果进行对齐和稳定化。`--one-pass` 只解码输入一次，但不能使用未来帧做完整插值和平滑；指定 `--profile` 会输出解码、检测、对齐、管道写入和 ffmpeg 收尾耗时。

## FunASR 句子切片

加上 `--split` 后，数据集入口会并行执行 FunASR 和人脸处理，再按 ASR 产生的音频秒级时间切分结果。ASR 语言不指定时自动识别；也可以使用 FunASR 支持的语言名，例如：

```bash
python process_video_dataset_robust.py \
  --input /path/to/raw_dataset \
  --output /path/to/processed_dataset \
  --split \
  --language 中文 \
  --asr-device cuda
```

CPU 运行：

```bash
python process_video_dataset_robust.py \
  --input /path/to/raw_dataset \
  --output /path/to/processed_dataset \
  --split \
  --language en \
  --asr-device cpu
```

也可以直接切分一个视频或音频：

```bash
python sentence_level_split_funasr.py \
  --input /path/to/video.mp4 \
  --output /path/to/video.sentences.txt \
  --language zh
```

切分输出是 UTF-8 文本，时间基准为媒体音频时间轴，格式为：

```text
start_sec\tend_sec\ttext
0.000\t3.420\t这是第一句话。
```

FunASR/模型版本提供逐单元时间戳时，脚本优先使用这些时间戳；没有可用时间戳时，使用 FSMN-VAD 的语音区间，并按标点和文本长度分配句子时间。这种回退是时间近似，不是强制对齐。

句子生成后会再次合并短句：时长严格小于 2 秒的句子并入上一句；如果第一句小于 2 秒，则并入第二句。唯一一句短文本会保持原样。

启用 `--split` 的输出还包括：

```text
processed_dataset/
├── split/<相对路径>.sentences.txt
├── videos/<相对路径>-s0001.mp4
├── audios/<相对路径>-s0001.wav
├── landmark/<相对路径>-s0001.pkl
├── video.list
└── audio.list
```

音频切片固定为单声道 16 kHz PCM WAV。句子时间使用秒，不依赖视频 FPS，因此可以处理不同帧率和纯音频输入。

## 主要参数

数据集入口：

| 参数 | 作用 |
| --- | --- |
| `--input` / `--output` | 输入数据集和输出目录，必填 |
| `--workers` | 并行 worker 数；`--split` 下默认按 GPU 数量设置 |
| `--split` | 启用 FunASR 句子切片及视频/音频/landmark 切片 |
| `--language` | FunASR 语言；省略则自动识别 |
| `--asr-device` | `auto`、`cpu` 或 `cuda` |
| `--gpus 0,1` | `--split` 时指定 ASR/人脸 worker 使用的 GPU |
| `--force` | 覆盖已有结果 |
| `--landmark-stride` | 每隔多少帧做人脸检测，Robust 数据集入口默认 1 |
| `--detector-upsample` | dlib 检测上采样次数，Robust 入口默认 1 |
| `--audio-sample-rate` | 音频切片采样率，默认 16000 |

查看完整参数：

```bash
python process_video_dataset_robust.py --help
python sentence_level_split_funasr.py --help
```

## 常见检查

先确认外部程序和 Python 依赖：

```bash
ffmpeg -version
ffprobe -version
python -c "import cv2, dlib, funasr, torch; print('dependencies ok')"
```

建议先用 `--limit 1` 试跑，再扩大 worker 数量。CUDA 下使用 `--split` 时，`--gpus` 和 `--workers` 会决定 GPU 的轮询分配；CPU 下直接使用 `--asr-device cpu`，不需要设置 `--gpus`。
