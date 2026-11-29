
import argparse
import json
import queue
import threading
import sys
import time
import urllib.request

import gi

gi.require_version("Gst", "1.0")
from gi.repository import Gst, GLib

import pyds


# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------

API_URL = "http://192.168.65.254:8000/api/detections"
VIDEO_API_URL = "http://192.168.65.254:8000/api/video/frame"

VIDEO_FRAME_INTERVAL = 2

video_frame_queue = queue.Queue(maxsize=1)
analytics_queue = queue.Queue(maxsize=1)

DEEPSTREAM = "/opt/nvidia/deepstream/deepstream"

ACTIVE_MODEL = "yolov8n"  # Change to "yolov8n" when ready

TRACKER_CONFIG = "/workspace/deepstream/config/config_tracker_IOU.yml"

TRAFFICCAMNET_CONFIG = "/workspace/deepstream/config/trafficcamnet.txt"
YOLO_CONFIG = "/workspace/deepstream/config/yolov8n.txt"
YOLO_LABELS = "/workspace/deepstream/DeepStream-Yolo/labels.txt"

TRAFFICCAMNET_CLASS_NAMES = {
    0: "car",
    1: "bicycle",
    2: "person",
    3: "road_sign",
}

def load_yolo_class_names():
    with open(YOLO_LABELS, encoding="utf-8") as f:
        return {
            i: line.strip()
            for i, line in enumerate(f)
            if line.strip()
        }

if ACTIVE_MODEL == "yolov8n":
    MODEL_CONFIG = YOLO_CONFIG
    CLASS_NAMES = load_yolo_class_names()
else:
    MODEL_CONFIG = TRAFFICCAMNET_CONFIG
    CLASS_NAMES = TRAFFICCAMNET_CLASS_NAMES

UNKNOWN_TRACK_ID = 18446744073709551615

Gst.init(None)


# ---------------------------------------------------------
# ANALYTICS
# ---------------------------------------------------------

stats = {
    "frames": 0,
    "detections": 0,
    "classes": {},
    "track_ids": set(),
    "events_sent": 0,
    "backend_errors": 0,
}

video_frames_sent = 0
video_frames_seen = 0

start_time = time.time()


# ---------------------------------------------------------
# BACKEND COMMUNICATION
# ---------------------------------------------------------

def post_request(url, data, content_type, timeout=5):
    """Send data to the FastAPI backend."""

    request = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": content_type},
        method="POST",
    )

    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status == 200

    except Exception as error:
        print(
            f"Backend request failed: {error}",
            file=sys.stderr,
            flush=True,
        )
        return False


def send_to_backend(event):
    """Send detection analytics to FastAPI."""

    payload = json.dumps(event).encode("utf-8")

    return post_request(
        API_URL,
        payload,
        "application/json",
        timeout=3,
    )


def queue_analytics_event(event):
    """Queue the latest analytics event without blocking DeepStream."""
    try:
        analytics_queue.put_nowait(event)
    except queue.Full:
        try:
            analytics_queue.get_nowait()
        except queue.Empty:
            pass
        try:
            analytics_queue.put_nowait(event)
        except queue.Full:
            pass


def analytics_sender_worker():
    """Send analytics events in a background thread."""
    while True:
        event = analytics_queue.get()
        try:
            if send_to_backend(event):
                stats["events_sent"] += 1
            else:
                stats["backend_errors"] += 1
        except Exception as error:
            stats["backend_errors"] += 1
            print(f"Analytics sender error: {error}", file=sys.stderr, flush=True)


def send_video_frame(jpeg_data):
    """Send an encoded JPEG frame to FastAPI."""

    global video_frames_sent

    if not jpeg_data.startswith(b"\xff\xd8"):
        print("Invalid JPEG frame received from encoder.", file=sys.stderr)
        return False

    success = post_request(
        VIDEO_API_URL,
        jpeg_data,
        "image/jpeg",
        timeout=2,
    )

    if success:
        video_frames_sent += 1

    return success


def video_sender_worker():
    """Upload the newest frame without retrying stale frames."""
    while True:
        jpeg_data = video_frame_queue.get()
        try:
            send_video_frame(jpeg_data)
        except Exception as error:
            print(f"Video frame dropped: {error}", file=sys.stderr, flush=True)


def queue_video_frame(jpeg_data):
    """Keep the newest frame and discard stale queued frames."""
    try:
        video_frame_queue.put_nowait(jpeg_data)
    except queue.Full:
        try:
            video_frame_queue.get_nowait()
        except queue.Empty:
            pass

        try:
            video_frame_queue.put_nowait(jpeg_data)
        except queue.Full:
            pass


# ---------------------------------------------------------
# VIDEO APPSINK CALLBACK
# ---------------------------------------------------------

def on_new_sample(sink):
    """Receive encoded JPEG frames from GStreamer."""

    global video_frames_seen

    sample = sink.emit("pull-sample")

    if sample is None:
        return Gst.FlowReturn.ERROR

    video_frames_seen += 1

    # Send one out of every three frames.
    if video_frames_seen % VIDEO_FRAME_INTERVAL != 0:
        return Gst.FlowReturn.OK

    buffer = sample.get_buffer()

    if buffer is None:
        return Gst.FlowReturn.ERROR

    success, map_info = buffer.map(Gst.MapFlags.READ)

    if not success:
        print("Could not map JPEG buffer.", file=sys.stderr)
        return Gst.FlowReturn.ERROR

    try:
        jpeg_data = bytes(map_info.data)
    finally:
        buffer.unmap(map_info)

    queue_video_frame(jpeg_data)

    return Gst.FlowReturn.OK


# ---------------------------------------------------------
# DEEPSTREAM METADATA EXTRACTION
# ---------------------------------------------------------

def extract_metadata(pad, info, user_data):
    """
    Extract detections and tracking IDs after NvTracker.
    Also prepare bounding boxes and labels for NvDsOSD.
    """

    buffer = info.get_buffer()

    if not buffer:
        return Gst.PadProbeReturn.OK

    batch_meta = pyds.gst_buffer_get_nvds_batch_meta(hash(buffer))

    if not batch_meta:
        return Gst.PadProbeReturn.OK

    frame_list = batch_meta.frame_meta_list

    while frame_list:

        try:
            frame_meta = pyds.NvDsFrameMeta.cast(frame_list.data)
        except StopIteration:
            break

        stats["frames"] += 1

        frame_objects = []

        obj_list = frame_meta.obj_meta_list

        while obj_list:

            try:
                obj_meta = pyds.NvDsObjectMeta.cast(obj_list.data)
            except StopIteration:
                break

            class_id = int(obj_meta.class_id)

            class_name = CLASS_NAMES.get(
                class_id,
                f"class_{class_id}",
            )

            track_id = int(obj_meta.object_id)

            # ---------------------------------------------
            # Bounding box styling
            # ---------------------------------------------

            rect = obj_meta.rect_params

            rect.border_width = 3
            rect.border_color.set(
                0.0,
                1.0,
                0.0,
                1.0,
            )

            # ---------------------------------------------
            # Tracking label styling
            # ---------------------------------------------

            if track_id == UNKNOWN_TRACK_ID:
                label = class_name
            else:
                label = f"{class_name} | ID: {track_id}"

            text_params = obj_meta.text_params

            text_params.display_text = label
            text_params.font_params.font_name = "Serif"
            text_params.font_params.font_size = 12

            text_params.font_params.font_color.set(
                1.0,
                1.0,
                1.0,
                1.0,
            )

            text_params.set_bg_clr = 1

            text_params.text_bg_clr.set(
                0.0,
                0.0,
                0.0,
                0.8,
            )

            # ---------------------------------------------
            # Detection information
            # ---------------------------------------------

            detection = {
                "class": class_name,
                "class_id": class_id,
                "confidence": round(
                    float(obj_meta.confidence),
                    4,
                ),
                "track_id": (
                    track_id
                    if track_id != UNKNOWN_TRACK_ID
                    else None
                ),
                "bbox": {
                    "left": round(float(rect.left), 2),
                    "top": round(float(rect.top), 2),
                    "width": round(float(rect.width), 2),
                    "height": round(float(rect.height), 2),
                },
            }

            frame_objects.append(detection)

            stats["detections"] += 1

            stats["classes"][class_name] = (
                stats["classes"].get(class_name, 0) + 1
            )

            if detection["track_id"] is not None:
                stats["track_ids"].add(
                    (int(frame_meta.source_id), track_id)
                )

            try:
                obj_list = obj_list.next
            except StopIteration:
                break

        # ---------------------------------------------
        # Send frame analytics
        # ---------------------------------------------

        if frame_objects:

            event = {
                "frame": int(frame_meta.frame_num),
                "source_id": int(frame_meta.source_id),
                "objects": frame_objects,
            }

            queue_analytics_event(event)

        try:
            frame_list = frame_list.next
        except StopIteration:
            break

    return Gst.PadProbeReturn.OK


# ---------------------------------------------------------
# DYNAMIC VIDEO SOURCE LINKING
# ---------------------------------------------------------

def on_decode_pad(decodebin, pad, streammux):
    """Connect the decoded video pad to nvstreammux."""

    caps = pad.get_current_caps()

    if not caps:
        caps = pad.query_caps(None)

    if not caps or caps.get_size() == 0:
        return

    media_type = caps.get_structure(0).get_name()

    if not media_type.startswith("video/"):
        return

    sink_pad = streammux.request_pad_simple("sink_0")

    if sink_pad is None:
        raise RuntimeError(
            "Could not request nvstreammux sink_0"
        )

    if sink_pad.is_linked():
        return

    result = pad.link(sink_pad)

    if result != Gst.PadLinkReturn.OK:
        raise RuntimeError(
            f"Could not link video decoder: {result}"
        )

    print(
        "Video decoder connected to nvstreammux.",
        flush=True,
    )


# ---------------------------------------------------------
# PIPELINE HELPER
# ---------------------------------------------------------

def create_element(factory_name, element_name):
    """Create a GStreamer element or raise a useful error."""

    element = Gst.ElementFactory.make(
        factory_name,
        element_name,
    )

    if element is None:
        raise RuntimeError(
            f"Could not create GStreamer element: {factory_name}"
        )

    return element


def link_elements(elements):
    """Link a sequence of GStreamer elements."""

    for index in range(len(elements) - 1):

        current = elements[index]
        following = elements[index + 1]

        if not current.link(following):
            raise RuntimeError(
                f"Could not link {current.get_name()} "
                f"to {following.get_name()}"
            )


# ---------------------------------------------------------
# MAIN DEEPSTREAM APPLICATION
# ---------------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="VisionTrack AI DeepStream application"
    )

    parser.add_argument(
        "--input",
        default=(
            f"{DEEPSTREAM}/samples/streams/"
            "sample_1080p_h264.mp4"
        ),
        help="Input video file path",
    )

    args = parser.parse_args()

    # ---------------------------------------------
    # Create pipeline
    # ---------------------------------------------

    pipeline = Gst.Pipeline.new(
        "visiontrack-pipeline"
    )

    if pipeline is None:
        raise RuntimeError(
            "Could not create GStreamer pipeline"
        )

    # ---------------------------------------------
    # Create source and inference elements
    # ---------------------------------------------

    source = create_element(
        "nvurisrcbin",
        "video-source",
    )

    streammux = create_element(
        "nvstreammux",
        "stream-muxer",
    )

    queue = create_element(
        "queue",
        "inference-queue",
    )

    infer = create_element(
        "nvinfer",
        "primary-inference",
    )

    tracker = create_element(
        "nvtracker",
        "object-tracker",
    )

    # ---------------------------------------------
    # Convert to RGBA before OSD
    # ---------------------------------------------

    pre_osd_convert = create_element(
        "nvvideoconvert",
        "pre-osd-converter",
    )

    rgba_caps = create_element(
        "capsfilter",
        "rgba-caps",
    )

    # ---------------------------------------------
    # Draw bounding boxes and tracking labels
    # ---------------------------------------------

    osd = create_element(
        "nvdsosd",
        "onscreen-display",
    )

    # ---------------------------------------------
    # Convert OSD output to I420
    # ---------------------------------------------

    convert = create_element(
        "nvvideoconvert",
        "video-converter",
    )

    caps_filter = create_element(
        "capsfilter",
        "jpeg-input-format",
    )

    # ---------------------------------------------
    # NVIDIA JPEG encoder and appsink
    # ---------------------------------------------

    jpeg_encoder = create_element(
        "nvjpegenc",
        "jpeg-encoder",
    )

    sink = create_element(
        "appsink",
        "video-appsink",
    )

    # ---------------------------------------------
    # Add all elements to pipeline
    # ---------------------------------------------

    elements = [
        source,
        streammux,
        queue,
        infer,
        tracker,
        pre_osd_convert,
        rgba_caps,
        osd,
        convert,
        caps_filter,
        jpeg_encoder,
        sink,
    ]

    for element in elements:
        pipeline.add(element)

    # ---------------------------------------------
    # Configure video source
    # ---------------------------------------------

    source.set_property(
        "type",
        1,
    )

    source.set_property(
        "uri",
        Gst.filename_to_uri(args.input),
    )

    source.set_property(
        "file-loop",
        True,
    )

    # ---------------------------------------------
    # Configure streammux
    # ---------------------------------------------

    streammux.set_property("batch-size", 1)
    streammux.set_property("width", 1280)
    streammux.set_property("height", 720)
    streammux.set_property(
        "batched-push-timeout",
        40000,
    )
    streammux.set_property("live-source", 0)
    streammux.set_property("gpu-id", 0)

    # ---------------------------------------------
    # Configure primary inference
    # ---------------------------------------------

    infer.set_property(
        "config-file-path",
        MODEL_CONFIG,
    )

    # ---------------------------------------------
    # Configure tracker
    # ---------------------------------------------

    tracker.set_property("tracker-width", 640)
    tracker.set_property("tracker-height", 384)

    tracker.set_property(
        "ll-lib-file",
        f"{DEEPSTREAM}/lib/libnvds_nvmultiobjecttracker.so",
    )

    tracker.set_property(
        "ll-config-file",
        TRACKER_CONFIG,
    )

    tracker.set_property("gpu-id", 0)

    # ---------------------------------------------
    # Configure RGBA conversion
    # ---------------------------------------------

    rgba_caps.set_property(
        "caps",
        Gst.Caps.from_string(
            "video/x-raw(memory:NVMM),format=RGBA"
        ),
    )

    # ---------------------------------------------
    # Configure OSD
    # ---------------------------------------------

    # 0 = GPU processing mode.
    # OSD receives RGBA frames in NVIDIA memory.
    osd.set_property("process-mode", 0)
    osd.set_property("display-bbox", True)
    osd.set_property("display-text", True)

    # ---------------------------------------------
    # Configure I420 output for nvjpegenc
    # ---------------------------------------------

    caps_filter.set_property(
        "caps",
        Gst.Caps.from_string(
            "video/x-raw(memory:NVMM),format=I420,width=960,height=540"
        ),
    )

    jpeg_encoder.set_property("gpu-id", 0)

    # ---------------------------------------------
    # Configure appsink
    # ---------------------------------------------

    sink.set_property("emit-signals", True)
    sink.set_property("max-buffers", 1)
    sink.set_property("drop", True)
    sink.set_property("sync", False)
    sink.set_property("async", False)

    sink.connect(
        "new-sample",
        on_new_sample,
    )

    # ---------------------------------------------
    # Link inference pipeline
    # ---------------------------------------------

    link_elements([
        streammux,
        queue,
        infer,
        tracker,
    ])

    # ---------------------------------------------
    # Link complete annotated video pipeline
    # ---------------------------------------------

    link_elements([
        tracker,
        convert,
        caps_filter,
        jpeg_encoder,
        sink,
    ])

    # ---------------------------------------------
    # Connect dynamic video decoder
    # ---------------------------------------------

    source.connect(
        "pad-added",
        on_decode_pad,
        streammux,
    )

    # ---------------------------------------------
    # Attach metadata probe after tracker
    # ---------------------------------------------

    tracker_src_pad = tracker.get_static_pad("src")

    if tracker_src_pad is None:
        raise RuntimeError(
            "Could not get tracker source pad"
        )

    tracker_src_pad.add_probe(
        Gst.PadProbeType.BUFFER,
        extract_metadata,
        None,
    )

    # ---------------------------------------------
    # GStreamer event loop
    # ---------------------------------------------

    loop = GLib.MainLoop()

    bus = pipeline.get_bus()
    bus.add_signal_watch()

    def on_message(bus, message, loop):

        if message.type == Gst.MessageType.EOS:

            print(
                "\nVideo ended. Restarting from the beginning...",
                flush=True,
            )

            seek_success = pipeline.seek_simple(
                Gst.Format.TIME,
                Gst.SeekFlags.FLUSH | Gst.SeekFlags.KEY_UNIT,
                0,
            )

            if seek_success:
                print("SUCCESS: Video restarted from the beginning.", flush=True)
            else:
                print("WARNING: Video seek failed. Looping is not available.", flush=True)


        elif message.type == Gst.MessageType.ERROR:

            error, debug = message.parse_error()

            print(
                f"\nGStreamer ERROR: {error}",
                file=sys.stderr,
                flush=True,
            )

            print(
                f"Debug: {debug}",
                file=sys.stderr,
                flush=True,
            )

            loop.quit()

    bus.connect(
        "message",
        on_message,
        loop,
    )

    # ---------------------------------------------
    # Start pipeline
    # ---------------------------------------------

    print(
        "\nStarting VisionTrack AI DeepStream pipeline...",
        flush=True,
    )

    print(
        f"Input: {args.input}",
        flush=True,
    )

    print(
        "Video path: RGBA -> OSD -> I420 -> JPEG -> FastAPI",
        flush=True,
    )

    threading.Thread(
        target=analytics_sender_worker,
        daemon=True,
        name="analytics-sender",
    ).start()

    threading.Thread(
        target=video_sender_worker,
        daemon=True,
        name="video-sender",
    ).start()

    result = pipeline.set_state(
        Gst.State.PLAYING
    )

    if result == Gst.StateChangeReturn.FAILURE:
        raise RuntimeError(
            "Pipeline failed to enter PLAYING state"
        )

    try:
        loop.run()

    except KeyboardInterrupt:

        print(
            "\nStopping pipeline...",
            flush=True,
        )

    finally:

        pipeline.set_state(
            Gst.State.NULL
        )

    # ---------------------------------------------
    # Final analytics summary
    # ---------------------------------------------

    elapsed = time.time() - start_time

    summary = {
        "backend_events_sent": stats["events_sent"],
        "backend_errors": stats["backend_errors"],
        "frames_processed": stats["frames"],
        "total_detections": stats["detections"],
        "unique_tracking_ids": len(stats["track_ids"]),
        "class_detection_counts": stats["classes"],
        "video_frames_seen": video_frames_seen,
        "video_frames_sent": video_frames_sent,
        "elapsed_seconds": round(elapsed, 2),
        "average_processing_fps": (
            round(stats["frames"] / elapsed, 2)
            if elapsed > 0
            else 0
        ),
    }

    print(
        "\n===== VISIONTRACK SUMMARY =====",
        flush=True,
    )

    print(
        json.dumps(summary, indent=2),
        flush=True,
    )


if __name__ == "__main__":
    main()
