# codec-video-prep 推理接入说明

codec-video-prep 把本地视频转换成 RGB 画布和对应的源 patch 位置，提供 `adaptive_pwindow`、`adaptive_rdo`、`readiness` 三种策略。调用方通过同一个 Python 接口取得结果，再交给模型的输入构造函数。包负责视频预处理，不包含模型权重、PyTorch 或文本生成服务。

## 安装

已验证的 wheel 面向 Linux x86_64 和 CPython 3.10、3.11。按 Python 版本选择 wheel，`cp310` 对应 3.10，`cp311` 对应 3.11。wheel 带有原生扩展和 patched FFmpeg 共享库。启用 AV1 的 wheel 也带有 dav1d。

在 whl 所在目录执行下面的命令。示例使用独立环境；把 `python3.10` 换成 `python3.11` 即可安装另一版本。

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
# 只匹配当前解释器对应的一个文件
python -m pip install ./codec_video_prep-0.3.1-cp310-cp310-*.whl
codec-video-prep-doctor
```

系统还需要 `ffprobe` 命令读取视频元信息。Ubuntu/Debian 可执行 `sudo apt-get install ffmpeg`；其他系统通过各自的软件包管理器安装 FFmpeg。这里的系统命令负责探测等辅助操作，bitcost 解码由 whl 内置的 patched 库完成。NumPy 依赖为 `>=1.23,<2`；已有 NumPy 2 的推理服务请为预处理建立独立环境。

已有 0.3.1 wheel 可直接安装，也可以按 [README](../README.md#build-from-source) 从源码构建。[TestPyPI](https://test.pypi.org/project/codec-video-prep/0.3.0/) 提供 0.3.0 的 wheel。离线安装前需要下载 Python 依赖，再用 `--no-index --find-links` 安装。

## 第一次调用

```python
from codec_video_prep import prepare_video

result = prepare_video(
    video="demo.mp4",
    out_dir="prepared/demo_adaptive_pwindow",
    strategy="adaptive_pwindow",
    target_canvas=64,
    num_sampled_frames=512,
    patch=16,
    block_size=3,
    max_pixels=313600,
)

images = result.images                 # 按输出顺序排列的 RGB PIL.Image 列表
src_positions = result.src_positions   # int32，形状 [总 patch 数, 3]
payload = result.as_model_payload()    # images、src_positions、fps、meta
print(len(images), src_positions.shape, result.timings)
```

`out_dir` 必须不存在或为空。不同视频、策略、预算应使用不同目录。失败时保留已写文件，并在 `inference_manifest.json` 中记录 `FAILED`；修正原因后换新目录重试。接口不会自动复用旧输出或静默更换算法。

命令行提供相同入口：

```bash
codec-video-prep-infer \
  --video demo.mp4 \
  --out-dir prepared/demo_adaptive_pwindow \
  --strategy adaptive_pwindow \
  --target-canvas 64 \
  --num-sampled-frames 512 \
  --patch 16 --block-size 3 --max-pixels 313600
```

`python -m codec_video_prep.inference` 也可使用相同参数。旧命令 `codec-video-prep`、`cv-preinfer` 和旧 Python API 继续保留。

## 选择策略

| 策略名 | 处理方式 | 预算语义 |
| --- | --- | --- |
| `adaptive_pwindow` | 每段保留一个完整帧锚点，按 bitcost 能量给各段分配不同数量的 P-window 画布 | 默认 64 张对应 16 个段、总计 48 个 P-window；每段默认分配 0 至 7 个，要求全局预算可行 |
| `adaptive_rdo` | event sparse GOP 候选、RDO 选择与 dense source-time 拼图；开启自适应锚点提议 | `target_canvas` 同步设置 RDO 的全局预算上限；自适应提议不会取消这个上限，实际数量以输出为准 |
| `readiness` | 用自动阈值按内容分组，默认每组 32 至 64 个采样帧，并按源时间拼图 | 默认 Readiness 不使用 `target_canvas` 约束数量；输出由阈值、分组数量和每组画布数决定，必须读取实际输出数量 |

切换时只改策略和输出目录：

```python
rdo = prepare_video("demo.mp4", "prepared/demo_rdo",
                    strategy="adaptive_rdo")
ready = prepare_video("demo.mp4", "prepared/demo_readiness",
                      strategy="readiness")
```

这些默认参数适合复现本次 512 个候选帧、TC64、patch16、block3、MP313600 的接入路径。已有 checkpoint 应继续使用其训练时的采样、几何、策略及时间表达约定。短视频或可用候选不足时以实际输出为准，不用重复图片凑预算。

## 接入模型推理

将预处理结果插入原来“读取视频帧”与“构造模型输入”之间。以下函数可直接放入推理服务；`make_model_inputs` 使用该 checkpoint 已有的 codec 输入构造函数。

```python
from codec_video_prep import prepare_video


def infer_video(video, output_dir, question, *, model, make_model_inputs,
                strategy="adaptive_pwindow"):
    prepared = prepare_video(video, output_dir, strategy=strategy,
                             target_canvas=64, num_sampled_frames=512,
                             patch=16, block_size=3, max_pixels=313600)
    model_inputs = make_model_inputs(
        question=question,
        images=prepared.images,
        src_positions=prepared.src_positions,
        fps=prepared.fps,
        meta=prepared.meta,
    )
    return model.generate(**model_inputs)
```

画布中的 patch 可以来自不同原始帧。codec 模型的输入构造函数必须同时消费图片和源位置，按训练约定生成位置编码、时间文本与视觉占位符。只把 `images` 当普通视频帧传给 processor 会丢失这些信息。也不要根据画布序号生成原视频时间。

包中保留早期 LLaVA-OneVision 的 `prepare_llava_onevision_inputs` 辅助函数，供使用该时间文本协议和 `patch_positions` 输入的模型接入：

```python
from codec_video_prep.integrations.llava_onevision import prepare_llava_onevision_inputs

# text 是当前 checkpoint 按 chat template 构造的文本，需包含视觉占位区域。
inputs = prepare_llava_onevision_inputs(
    processor=processor,
    text=text,
    codec_result=result.as_model_payload(),
    max_pixels=313600,
    spatial_merge_size=2,
    timestamp_decimals=1,
)
# 按现有框架将 inputs 移到模型设备，随后 model.generate(**inputs)。
```

该辅助函数采用逐段 `<seconds>` 时间文本；使用 H0 point/range 等其他训练协议的 OV2.1/OV2.5 checkpoint，应沿用其现有 serializer。它不会自动识别 checkpoint 的时间协议。processor 的 patch size、spatial merge 与画布网格必须一致；出现 position length mismatch 时应检查几何与协议，不应截断位置数组。

## 返回值和输出文件

| 返回字段 | 内容 |
| --- | --- |
| `images` | 按 manifest 顺序读取的 RGB PIL 图片；每次访问都会重新读取 |
| `canvas_files` | 画布文件的绝对路径列表，可用于延迟读取 |
| `src_positions` | 每一行是 `(原视频零基帧序号, 源 patch 行, 源 patch 列)`，顺序与各画布内的 raster patch 对齐 |
| `frame_ids` | 实际采样的原视频零基帧序号 |
| `fps` | 视频探测得到的平均 FPS |
| `patch_times_seconds` | `src_positions[:, 0] / fps`；无效位置返回 -1。这是帧序号换算值，VFR 视频不能当作精确 PTS |
| `meta` | `meta.json` 内容，包括分组、画布几何、解码与计时信息 |
| `timings` | 各阶段耗时，单位秒 |

输出目录至少包含 `inference_manifest.json`、`meta.json`、`canvas_*.png`、`src_patch_position.npy`、`frame_ids.npy`。RDO 还会按现有流程输出事件和选取单元等 sidecar。默认 PNG 保留像素；可通过 `canvas_format="npy"` 输出 RGB uint8 数组，或用 `"jpg"` 对齐已有 JPEG 缓存。

已完成输出可整体移动，再读取：

```python
from codec_video_prep import load_inference_result
result = load_inference_result("prepared/demo_adaptive_pwindow")
```

读取接口检查完成标记、文件存在性、图片尺寸和位置数组长度；它不重新解码视频。输出目录的完整性由保存方负责。

## 调整参数

常用参数可直接传入 `prepare_video`：

| 参数 | 默认值 | 含义 |
| --- | --- | --- |
| `target_canvas` | 64 | 画布预算；三种策略的精确含义见上表 |
| `num_sampled_frames` | 512 | `uniform_count` 候选采样帧数 |
| `patch` | 16 | 视觉 patch 边长，应与模型一致 |
| `block_size` | 3 | 选块粒度，表示 3×3 patch 的块 |
| `max_pixels` | 313600 | 预处理几何缩放的像素预算，实际画布尺寸由网格对齐决定 |
| `thread_type`、`thread_count` | `slice`、1 | native reader 线程配置 |
| `canvas_format` | `png` | `png`、`jpg` 或 `npy` |
| `pwindow_window_mode` | `uniform` | P-window 内均匀划窗；可改为 `energy`，与段间自适应分配独立 |
| `adaptive_pwindow_min_windows`、`adaptive_pwindow_max_windows` | 0、7 | 每段 P-window 数量边界 |
| `adaptive_pwindow_allocation_power` | 1.0 | 段间能量分配指数 |
| `readiness_sum_threshold_mode` | `auto`，仅 readiness preset | 自动分组阈值模式 |

高级参数沿用 `BitcostReadinessConfig` 字段，未知拼写会报错。可以先查看完整配置而不解码：

```python
from dataclasses import asdict
from codec_video_prep import build_inference_config

cfg = build_inference_config("demo.mp4", "prepared/inspect",
                             strategy="adaptive_rdo")
print(asdict(cfg))
```

命令行的 `--options-json options.json` 接收高级参数字典，例如 `{"canvas_format": "npy", "pwindow_window_mode": "energy"}`。策略对应的 `grouping_mode` 由入口负责设置；不要用高级参数把策略改成另一种。改变任何参数后使用新输出目录。native 线程设置使用进程环境变量，同一服务中的多线程调用应采用相同线程配置；需要不同配置时用独立进程。

## 视频支持与错误处理

本次 whl 包含 H.264、HEVC、VP9、AV1 的 bitcost 路径。MPEG-2 等其他 codec 没有对应的 bitcost 实现；文件后缀 `.mp4`、`.mkv`、`.ts` 不能代替 codec 检查。可先执行：

```bash
ffprobe -v error -select_streams v:0 -show_entries stream=codec_name \
  -of default=noprint_wrappers=1 demo.mp4
```

默认顺序解码。自适应分配与 sparse 解码是独立选项；本接口不默认开启 AV1 sparse 环境开关，也不默认开启并行 segment 解码。全片采样和跨段预算需要看到全片候选，因此该接口用于离线文件预处理，不是在线摄像头流接口。

| 问题 | 处理 |
| --- | --- |
| `not a supported wheel` | 检查 Python ABI、Linux x86_64 和 wheel 文件名是否匹配；macOS、ARM、Alpine musl 不使用本次文件 |
| `ffprobe` 找不到 | 安装系统 FFmpeg，并确认 `ffprobe` 在 PATH 中 |
| native import 失败或共享库缺失 | 在干净虚拟环境重装正确 whl，运行 doctor；不要手工把系统 FFmpeg 库替换进包 |
| 没有 bitcost 或 codec 不支持 | 检查实际 codec 和输入文件，保留失败目录；不以全零分数代替成功 |
| `out_dir must be empty` | 使用新的输出目录，完成结果用 `load_inference_result` 读取 |
| 显存或文本上下文不足 | 调低画布预算与像素预算，并用实际 processor 检查视觉与文本总 token；TC 不等于上下文总 token |

预处理可以先在 CPU 独立进程中完成，再把落盘结果交给 GPU 推理进程。包本身不申请 GPU。
