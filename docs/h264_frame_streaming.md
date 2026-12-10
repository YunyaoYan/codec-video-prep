# H.264 frame 并行与秒级 streaming

输入从**已经编码好的码流**开始：连续解码/codec 特征 → 每秒选 patch/拼图 → 消费者。此功能不执行编码，也不包含模型推理。

## 改动

- `ffmpeg_patch/bitcost_only/h264_frame_thread_bitcost.patch`：在 picture 发布给 frame 线程前分配 bitcost buffer，修复 frame 模式输出 `bitcost=None` 的问题。
- `build_pixel_ffmpeg.sh`：在原 bitcost 结构补丁后应用这个修复。
- `native/cv_reader_stream.h`：新增 `read_video_stream`，沿用现有像素和特征导出函数；连续会话、PTS 采样、回调、EOF drain、线程参数和分阶段计时。
- `scripts/demo_h264_streaming.py`：每秒一个窗口，生成 1 anchor + 3 个 PWindow 拼图；可选选图进程、有界队列、按源顺序消费。
- `scripts/validate_h264_frame_streaming.py`：独立进程中的单线程/多线程逐帧数值对照。

原 collector 在宏块解码时才创建 `H264Picture.bitcost_buf`，早先复制的 picture 引用仍是 NULL。现在软件 frame threading 在 `alloc_picture` 中预分配并初始化同一 version-2 布局，原有 CABAC/CAVLC 写入和 picture 引用计数共同使用该缓冲。单线程/slice collector 路径与现有 selected-frame API 默认值保持不变。

本接口目前只接受 H.264，使用 **pixel-capable / bitcost-only** FFmpeg 构建。未声称支持 full-skip 构建、其他 codec、所有 H.264 profile、损坏码流或选择性 collector bitmap。

## 构建

在新的 checkout 中执行项目现有构建步骤（构建脚本会重建 checkout 内的 build/install 输出）：

```bash
CVR_BUILD_JOBS=4 bash build_pixel_ffmpeg.sh
python -m pip install -e .
```

必须同时更新 FFmpeg 库和 Python 扩展。只更新扩展会在 frame 模式遇到缺失 bitcost 时明确报错。不要在一个进程里混载旧/新 FFmpeg；用新进程检查实际加载库。

## Native API

```python
from codec_video_prep import cv_reader_fast

def consume(frame):
    pts = frame["actual_pts"]
    source_time = frame["source_time_s"]
    bgr = frame["pixels"]
    costs = frame["bitcost"]["sub_mb_bit_cost"]
    # Store or process the owned arrays here.
    return True  # Return False to stop; exceptions propagate after cleanup.

stats = cv_reader_fast.read_video_stream(
    "input.mp4", consume,
    sample_fps=24.0,
    out_w=672, out_h=384,
    max_seconds=0.0,          # 0: read through EOF
    export_bitcost=1,
    paced=0,                  # 1: feed packets according to DTS
    decode_threads=4,         # 1..8
    decode_mode="frame",     # frame or slice; default is slice + 1 thread
)
```

- `frame_idx` 是本次连续会话中的解码输出序号。`source_time_s` 从第一张输出图像的 PTS 归零；`actual_pts`、`frame_pts` 和 `best_effort_timestamp` 保留原始时间戳整数。
- `sample_fps` 控制导出候选，不改变原始码流参考帧解码。`max_seconds` 是导出截止时间，不会把每秒窗口变成独立 GOP。
- `pixels` 为 BGR，bitcost 为 float32 sub-grid；数组拥有独立内存，可在后续解码和关闭后继续持有。
- 重建设置沿用原实验的 `skip_loop_filter=AVDISCARD_ALL`。这是同一重建约定下的单/多线程对照。
- `paced=1` 按相对首包 DTS 回放，需要 packet DTS；它模拟包持续到达，不等同于整秒码流一次到齐。
- native 返回 `actual_threads`、`active_thread_type`、帧/包数量及 `probe_s/read_s/send_s/receive_s/feature_s/pixels_s/callback_s` 等统计。内部线程可以与回调重叠，send/receive 阻塞时间不等于解码线程的全部 CPU 时间。

## 秒级拼图 demo

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python scripts/demo_h264_streaming.py input.mp4 \
  --threads 4 --fps 24 --max-seconds 30 --paced \
  --selection-workers 1 --output-dir output/stream-demo
```

默认输出每秒窗口的候选数量、拼图尺寸、就绪墙钟；`--paced` 增加窗口结束到消费者的延迟。`--output-dir` 可省略；提供时保存 NPZ，包含实际拼图、patch 来源位置和帧ID→源时间映射。输出目录必须是新目录。延迟相对名义整秒窗口末端计算；最后不足一秒的窗口可能显示负值，不应混入完整窗口的延迟统计。

每张拼图为 672×384，patch16、merge3；每窗口 4 张。窗口在下一窗口候选出现时关闭，EOF 会提交最后的部分窗口。`--selection-workers 0` 同进程处理；1/2 启用工作进程，最多排队 `2×workers` 个窗口，并按提交顺序消费。工作者返回真实拼图和位置数组，不只返回校验值；当前传输使用进程间复制，尚未做共享内存优化。

`stream_windows(..., consume=...)` 的消费者拿到这些数组，可以在该接口后接 Processor/GPU。该示例本身不运行模型，不包含 BF16/KV-cache 改动。

## 一致性验证

```bash
python scripts/validate_h264_frame_streaming.py \
  --video first.mp4 --video second.mp4 \
  --threads 2 4 8 --output-dir output/frame-validation
```

默认使用安装版本的单线程作为参照，完整解码每条视频的全部源帧。可用 `--max-seconds 6` 做小检查。若要对照独立旧库：

```bash
python scripts/validate_h264_frame_streaming.py \
  --runtime /path/to/new/runtime \
  --reference-runtime /path/to/old/runtime --reference-legacy \
  --video input.mp4 --threads 2 4 8 \
  --output-dir output/old-vs-new
```

`--reference-legacy` 仅用于旧 streaming API 尚无线程参数的情况。runtime 目录包含可导入的 `cv_reader_fast` 扩展，或 `codec_video_prep` 包。

验证工具检查实际 sub-bitcost 数组，记录最大绝对误差、MAE、差异元素数；核对帧序号、PTS、源时间、I/P/B 类型、宽高、codec 和网格元数据，检查 EOF/帧数。像素哈希只作为诊断，像素差异不会使 bitcost/身份检查失败。

`PASS_EXACT` 表示 bitcost 与身份全部精确相等。数值差异会产生 `REVIEW_REQUIRED` 和非零退出码，应检查差异大小与时序；这不等于一律认定微小差异不可接受。空特征、非有限值、网格错误或解码异常会写入 `FAILED.json`。工具不采用一个掩盖错帧的自动宽松阈值。

输出包含每视频结果、逐帧压缩 trace、单/多线程进程的扩展和实际 libavcodec 路径及哈希。对 Linux `/proc/self/maps` 可获取库身份；其他平台需额外核查加载库。输出可能含本机输入/库路径，分享原始结果前按需要处理。
