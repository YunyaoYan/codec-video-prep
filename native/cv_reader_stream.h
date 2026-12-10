#include <cmath>
#include <chrono>
#include <thread>

/* H.264 stream: one decode session, PTS-based sampling, owned callback arrays.
 * Included after the shared frame export helpers in cv_reader_fast.cpp. */
static PyObject *read_video_stream(PyObject *, PyObject *args, PyObject *kwargs) {
    const char *path;
    PyObject *callback;
    double sample_fps = 24.0, max_seconds = 0.0;
    int out_w = 672, out_h = 384, export_bitcost = 1, paced = 0, decode_threads = 1;
    const char *decode_mode = "slice";
    static const char *keys[] = {"path", "callback", "sample_fps", "out_w", "out_h", "max_seconds", "export_bitcost", "paced", "decode_threads", "decode_mode", nullptr};
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "sO|diidiiis", (char **)keys,
        &path, &callback, &sample_fps, &out_w, &out_h, &max_seconds, &export_bitcost, &paced, &decode_threads, &decode_mode)) return nullptr;
    if (!PyCallable_Check(callback) || !std::isfinite(sample_fps) || sample_fps <= 0 ||
        !std::isfinite(max_seconds) || max_seconds < 0 || out_w <= 0 || out_h <= 0 ||
        decode_threads < 1 || decode_threads > 8 ||
        (strcmp(decode_mode, "frame") != 0 && strcmp(decode_mode, "slice") != 0)) {
        PyErr_SetString(PyExc_ValueError, "expected callable callback, finite positive FPS/dimensions, nonnegative duration, 1..8 threads and frame/slice mode"); return nullptr;
    }
    AVFormatContext *fmt = nullptr;
    AVCodecContext *ctx = nullptr;
    AVPacket *pkt = nullptr;
    AVFrame *frame = nullptr;
    int decoded = 0, emitted = 0, packets = 0;
    double first_pts_s = 0, last_pts_s = -1, next_sample = 0;
    bool have_first = false, stop = false, ok = true;
    using Clock=std::chrono::steady_clock;
    auto since=[](Clock::time_point t){return std::chrono::duration<double>(Clock::now()-t).count();};
    double probe_s=0,read_s=0,send_s=0,receive_s=0,feature_s=0,pixels_s=0,callback_s=0;
    auto probe_start=Clock::now();
    auto release = [&]() {
        av_frame_free(&frame); av_packet_free(&pkt);
        avcodec_free_context(&ctx); avformat_close_input(&fmt);
    };
    if (avformat_open_input(&fmt, path, nullptr, nullptr) < 0 || avformat_find_stream_info(fmt, nullptr) < 0) {
        release(); PyErr_SetString(PyExc_RuntimeError, "open/probe failed"); return nullptr;
    }
    int si = av_find_best_stream(fmt, AVMEDIA_TYPE_VIDEO, -1, -1, nullptr, 0);
    if (si < 0) { release(); PyErr_SetString(PyExc_RuntimeError, "no video"); return nullptr; }
    AVStream *st = fmt->streams[si];
    if (st->codecpar->codec_id != AV_CODEC_ID_H264) {
        release(); PyErr_SetString(PyExc_ValueError, "read_video_stream currently supports H.264 only"); return nullptr;
    }
    const AVCodec *codec = avcodec_find_decoder(st->codecpar->codec_id);
    if (!codec) { release(); PyErr_SetString(PyExc_RuntimeError, "decoder unavailable"); return nullptr; }
    ctx = avcodec_alloc_context3(codec);
    if (!ctx || avcodec_parameters_to_context(ctx, st->codecpar) < 0) {
        release(); PyErr_NoMemory(); return nullptr;
    }
    ctx->thread_count = decode_threads;
    ctx->thread_type = strcmp(decode_mode,"frame")==0 ? FF_THREAD_FRAME : FF_THREAD_SLICE;
    // Preserve the existing production reader's reconstruction convention.
    ctx->skip_loop_filter = AVDISCARD_ALL;
    if (avcodec_open2(ctx, codec, nullptr) < 0) {
        release(); PyErr_SetString(PyExc_RuntimeError, "decoder open failed"); return nullptr;
    }
    pkt = av_packet_alloc(); frame = av_frame_alloc();
    if (!pkt || !frame) { release(); PyErr_NoMemory(); return nullptr; }
    probe_s=since(probe_start);
    auto receive = [&]() -> bool {
        while (!stop) {
            auto recv_start=Clock::now(); int ret;
            Py_BEGIN_ALLOW_THREADS
            ret = avcodec_receive_frame(ctx, frame);
            Py_END_ALLOW_THREADS
            receive_s+=since(recv_start);
            if (ret == AVERROR(EAGAIN) || ret == AVERROR_EOF) return true;
            if (ret < 0) { PyErr_Format(PyExc_RuntimeError, "decode failed: %d", ret); return false; }
            int64_t pts = frame->best_effort_timestamp;
            if (pts == AV_NOPTS_VALUE) pts = frame->pts;
            if (pts == AV_NOPTS_VALUE) { PyErr_SetString(PyExc_RuntimeError, "missing PTS"); return false; }
            double pts_s = pts * av_q2d(st->time_base);
            if (!have_first) { first_pts_s = pts_s; have_first = true; }
            double t = pts_s - first_pts_s;
            if (t + 1e-9 < last_pts_s) { PyErr_SetString(PyExc_RuntimeError, "nonmonotone PTS"); return false; }
            last_pts_s = t;
            int fid = decoded++;
            if (max_seconds > 0 && t >= max_seconds - 1e-9) { stop = true; av_frame_unref(frame); break; }
            if (t + 1e-9 >= next_sample) {
                auto feature_start=Clock::now();
                PyObject *item = build_frame_dict(frame, fid, ctx, export_bitcost, 0, "sub");
                feature_s+=since(feature_start);
                if (!item) return false;
                if (export_bitcost && PyDict_GetItemString(item, "bitcost") == Py_None) {
                    Py_DECREF(item);
                    PyErr_SetString(PyExc_RuntimeError, "missing H.264 bitcost; rebuild with the frame-thread patch");
                    return false;
                }
                auto pixels_start=Clock::now();
                PyObject *pixels = convert_frame_to_bgr(frame, out_w, out_h);
                pixels_s+=since(pixels_start);
                PyObject *time_value = PyFloat_FromDouble(t);
                if (!pixels || !time_value || PyDict_SetItemString(item, "pixels", pixels) < 0 ||
                    PyDict_SetItemString(item, "source_time_s", time_value) < 0 ||
                    add_frame_identity_fields(item, frame, pts) < 0) {
                    Py_XDECREF(pixels); Py_XDECREF(time_value); Py_DECREF(item); return false;
                }
                Py_DECREF(pixels); Py_DECREF(time_value);
                auto callback_start=Clock::now();
                PyObject *answer = PyObject_CallFunctionObjArgs(callback, item, nullptr);
                callback_s+=since(callback_start);
                Py_DECREF(item);
                if (!answer) return false;
                stop = answer == Py_False;
                Py_DECREF(answer);
                emitted++;
                next_sample = (std::floor((t + 1e-9) * sample_fps) + 1.0) / sample_fps;
            }
            av_frame_unref(frame);
        }
        return true;
    };
    int read_ret = 0;
    bool have_packet_clock = false;
    double first_packet_dts = 0.0, paced_sleep_s = 0.0;
    auto replay_epoch = std::chrono::steady_clock::now();
    while (!stop) {
        auto read_start=Clock::now();
        Py_BEGIN_ALLOW_THREADS
        read_ret=av_read_frame(fmt,pkt);
        Py_END_ALLOW_THREADS
        read_s+=since(read_start);
        if(read_ret<0) break;
        if (pkt->stream_index == si) {
            packets++;
            if (paced) {
                int64_t dts = pkt->dts;
                if (dts == AV_NOPTS_VALUE) {
                    PyErr_SetString(PyExc_RuntimeError, "paced replay requires packet DTS");
                    ok = false; av_packet_unref(pkt); break;
                }
                double stamp = dts * av_q2d(st->time_base);
                if (!have_packet_clock) { first_packet_dts = stamp; have_packet_clock = true; }
                double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now()-replay_epoch).count();
                double wait_s = stamp-first_packet_dts-elapsed;
                if (wait_s > 0) {
                    auto wait_start = std::chrono::steady_clock::now();
                    Py_BEGIN_ALLOW_THREADS
                    std::this_thread::sleep_for(std::chrono::duration<double>(wait_s));
                    Py_END_ALLOW_THREADS
                    paced_sleep_s += std::chrono::duration<double>(std::chrono::steady_clock::now()-wait_start).count();
                }
            }
            auto send_start=Clock::now(); int ret;
            Py_BEGIN_ALLOW_THREADS
            ret = avcodec_send_packet(ctx, pkt);
            Py_END_ALLOW_THREADS
            send_s+=since(send_start);
            if (ret == AVERROR(EAGAIN)) {
                ok = receive();
                if (ok && !stop) {
                    auto retry_start=Clock::now();
                    Py_BEGIN_ALLOW_THREADS
                    ret=avcodec_send_packet(ctx,pkt);
                    Py_END_ALLOW_THREADS
                    send_s+=since(retry_start);
                }
            }
            if (ret < 0 && !stop) { PyErr_Format(PyExc_RuntimeError, "send failed: %d", ret); ok = false; }
            if (ok && !stop) ok = receive();
        }
        av_packet_unref(pkt);
        if (!ok) break;
    }
    if (ok && !stop && read_ret != AVERROR_EOF) {
        PyErr_Format(PyExc_RuntimeError, "demux failed: %d", read_ret); ok = false;
    }
    if (ok && !stop) {
        int ret;
        Py_BEGIN_ALLOW_THREADS
        ret = avcodec_send_packet(ctx, nullptr);
        Py_END_ALLOW_THREADS
        if (ret >= 0 || ret == AVERROR_EOF) ok = receive();
        else { PyErr_Format(PyExc_RuntimeError, "drain failed: %d", ret); ok = false; }
    }
    int active_thread_type=ctx->active_thread_type, actual_threads=ctx->thread_count;
    release();
    if (!ok || PyErr_Occurred()) return nullptr;
    return Py_BuildValue("{s:i,s:i,s:i,s:d,s:d,s:d,s:i,s:i,s:d,s:d,s:d,s:d,s:d,s:d,s:d}", "decoded_frames", decoded,
        "candidate_frames", emitted, "packets_submitted", packets,
        "last_decoded_time_s", last_pts_s, "first_pts_s", first_pts_s, "paced_sleep_s", paced_sleep_s, "active_thread_type", active_thread_type, "actual_threads", actual_threads,
        "probe_s",probe_s,"read_s",read_s,"send_s",send_s,"receive_s",receive_s,"feature_s",feature_s,"pixels_s",pixels_s,"callback_s",callback_s);
}
