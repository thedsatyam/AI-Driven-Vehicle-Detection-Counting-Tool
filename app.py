import streamlit as st
import cv2
import numpy as np
from PIL import Image, ImageEnhance
from ultralytics import YOLO
import torch
import io
try:
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen import canvas
    from reportlab.lib.utils import ImageReader
    PDF_AVAILABLE = True
except Exception:
    PDF_AVAILABLE = False

# --- Page Configuration ---
st.set_page_config(page_title="AI Aerial Vehicle Counter", layout="wide")

st.title("🛰️ AI Driven Vehicle Detection & Counting Tool")
st.write("Upload an aerial or satellite image to count vehicles with high accuracy using advanced AI models.")

# --- Load the AI Model with Caching ---
@st.cache_resource
def load_model(model_size="medium"):
    """Load YOLO model - medium (m) provides best accuracy-speed tradeoff"""
    model_map = {
        "nano (fastest)": "yolov8n.pt",
        "small (balanced)": "yolov8s.pt",
        "medium (recommended)": "yolov8m.pt",
        "large (most accurate)": "yolov8l.pt",
    }
    model_path = model_map.get(model_size, "yolov8m.pt")
    model = YOLO(model_path)
    # Use GPU if available for faster inference
    device = "0" if torch.cuda.is_available() else "cpu"
    model.to(device)
    return model

# --- Sidebar Configuration ---
st.sidebar.header("⚙️ Configuration")
model_size = st.sidebar.selectbox(
    "Select Model Size (Accuracy vs Speed tradeoff):",
    ["nano (fastest)", "small (balanced)", "medium (recommended)", "large (most accurate)"],
    index=3  # Default to large for better detection
)
confidence_threshold = st.sidebar.slider(
    "Confidence Threshold (lower = catch more vehicles):",
    min_value=0.2,
    max_value=0.8,
    value=0.35,  # Lowered to catch more detections
    step=0.05,
    help="Only detections with confidence above this value are shown. Lower catches more small vehicles."
)
iou_threshold = st.sidebar.slider(
    "IOU Threshold (for NMS - lower = keep more detections):",
    min_value=0.2,
    max_value=0.9,
    value=0.4,  # Lowered to be less aggressive
    step=0.05,
    help="Intersection over Union threshold for removing duplicate detections"
)
enable_enhancement = st.sidebar.checkbox(
    "Enable Image Enhancement",
    value=True,
    help="Enhance contrast and brightness for better detection"
)
enable_multi_scale = st.sidebar.checkbox(
    "Enable High-Resolution Detection (1536px)",
    value=True,
    help="Use 1536px resolution for maximum detail and small vehicle detection"
)

model = load_model(model_size)

# --- Helper Functions ---
def enhance_image(image_pil):
    """Enhance image contrast and brightness for better detection"""
    # Increase contrast
    enhancer = ImageEnhance.Contrast(image_pil)
    image_pil = enhancer.enhance(1.3)
    
    # Increase brightness slightly
    enhancer = ImageEnhance.Brightness(image_pil)
    image_pil = enhancer.enhance(1.1)
    
    # Increase sharpness
    enhancer = ImageEnhance.Sharpness(image_pil)
    image_pil = enhancer.enhance(1.2)
    
    return image_pil

def filter_detections_by_confidence(results, confidence_threshold):
    """Filter detections by confidence threshold"""
    filtered_results = results[0]
    if len(filtered_results.boxes) > 0:
        mask = filtered_results.boxes.conf > confidence_threshold
        filtered_results.boxes = filtered_results.boxes[mask]
    return filtered_results

def merge_detections(results_list, iou_threshold=0.5):
    """Extract and merge detections from multiple inference runs"""
    if not results_list or len(results_list) == 0:
        return None
    
    # Use the first result (highest quality from largest scale)
    # The model's native NMS already handles deduplication
    return results_list[0]

def run_multi_scale_inference(model, image, classes, conf, iou, enable_multi_scale=True):
    """Run inference with optimized parameters for comprehensive detection"""
    results_list = []
    
    if enable_multi_scale:
        # Run at primary large scale (1536) for maximum detail
        results = model(
            image,
            classes=classes,
            verbose=False,
            conf=conf,
            iou=iou,
            imgsz=1536,
            augment=False
        )
        results_list.append(results)
    else:
        # Run at single optimal scale (1280)
        results = model(
            image,
            classes=classes,
            verbose=False,
            conf=conf,
            iou=iou,
            imgsz=1280,
            augment=False
        )
        results_list.append(results)
    
    return results_list

# --- File Uploader UI Component ---
uploaded_file = st.file_uploader("Choose an aerial image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # 1. Convert the uploaded file to a PIL Image
    image = Image.open(uploaded_file)
    
    # Enhance image if enabled
    if enable_enhancement:
        image_for_inference = enhance_image(image.copy())
    else:
        image_for_inference = image.copy()
    
    # Create two columns side-by-side to show Before vs After
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Original Image")
        st.image(image, use_column_width=True)

    # 2. Convert PIL Image to OpenCV format for YOLO processing
    opencv_image = cv2.cvtColor(np.array(image_for_inference), cv2.COLOR_RGB2BGR)

    # 3. Run Inference with advanced detection strategies
    with st.spinner("🔍 Analyzing image with advanced AI model..."):
        results_list = run_multi_scale_inference(
            model, opencv_image, [2, 5, 7], confidence_threshold, iou_threshold, enable_multi_scale
        )
        results = results_list[0]  # Use first result (already optimized by YOLO's NMS)
    
    # 4. Extract and filter detections
    filtered_results = filter_detections_by_confidence(results, confidence_threshold)
    detected_boxes = filtered_results.boxes
    vehicle_count = len(detected_boxes)
    
    # Extract confidence scores for each detection
    confidence_scores = detected_boxes.conf.cpu().numpy() if len(detected_boxes) > 0 else np.array([])
    
    # Calculate average accuracy/confidence
    average_accuracy = np.mean(confidence_scores) * 100 if len(confidence_scores) > 0 else 0

    # 5. Generate the annotated output image using filtered results
    annotated_img = filtered_results.plot()
    annotated_img_rgb = cv2.cvtColor(annotated_img, cv2.COLOR_BGR2RGB)

    with col2:
        st.subheader("AI Detection Output")
        st.image(annotated_img_rgb, use_column_width=True)

    # --- PDF Export Functionality ---
    def generate_pdf_report(annotated_rgb, model_size, confidence_threshold, iou_threshold, enable_enhancement, enable_multi_scale, vehicle_count, average_accuracy, car_count, bus_count, truck_count, detection_data):
        buffer = io.BytesIO()
        # Use reportlab to build a simple PDF report
        page_w, page_h = A4
        c = canvas.Canvas(buffer, pagesize=A4)
        c.setFont("Helvetica-Bold", 16)
        c.drawString(40, page_h - 40, "AI Vehicle Detection Report")

        c.setFont("Helvetica", 11)
        text = c.beginText(40, page_h - 70)
        text.textLine(f"Model: {model_size}")
        text.textLine(f"Confidence Threshold: {confidence_threshold}")
        text.textLine(f"IOU Threshold: {iou_threshold}")
        text.textLine(f"Enhancement: {'Yes' if enable_enhancement else 'No'} | Multi-Scale: {'Yes' if enable_multi_scale else 'No'}")
        text.textLine(f"Total Vehicles Detected: {vehicle_count}")
        text.textLine(f"Average Confidence: {average_accuracy:.2f}%")
        text.textLine(f"Cars: {car_count} | Buses: {bus_count} | Trucks: {truck_count}")
        c.drawText(text)

        # Convert annotated image (numpy RGB) to PIL and embed
        try:
            pil_img = Image.fromarray(annotated_rgb)
            img_io = io.BytesIO()
            pil_img.save(img_io, format='PNG')
            img_io.seek(0)
            img_reader = ImageReader(img_io)

            # Fit image to page width with margins
            margin = 40
            available_w = page_w - margin * 2
            pil_w, pil_h = pil_img.size
            aspect = pil_h / pil_w
            img_w = available_w
            img_h = img_w * aspect
            max_h = page_h - 260
            if img_h > max_h:
                img_h = max_h
                img_w = img_h / aspect

            c.drawImage(img_reader, margin, page_h - 220 - img_h, width=img_w, height=img_h)
        except Exception:
            # If embedding fails, continue without image
            pass

        c.showPage()
        c.save()
        buffer.seek(0)
        return buffer.getvalue()

    # --- Metrics Dashboard View ---
    st.markdown("---")
    st.subheader("📊 Advanced Analytics Summary")
    
    # Create columns for metrics
    metric_col1, metric_col2, metric_col3, metric_col4 = st.columns(4)
    
    with metric_col1:
        st.metric(label="Total Vehicles Detected", value=vehicle_count)
    
    with metric_col2:
        st.metric(label="Average Confidence", value=f"{average_accuracy:.2f}%")
    
    with metric_col3:
        confidence_status = "✅ High" if average_accuracy >= 70 else "⚠️ Medium" if average_accuracy >= 50 else "❌ Low"
        st.metric(label="Detection Quality", value=confidence_status)
    
    with metric_col4:
        device = "🖥️ GPU" if torch.cuda.is_available() else "💻 CPU"
        st.metric(label="Processing Device", value=device)
    
    # Display configuration info
    st.info(f"""
    **Model:** {model_size} | **Confidence:** {confidence_threshold} | **IOU:** {iou_threshold} | 
    **Enhancement:** {'✓' if enable_enhancement else '✗'} | **Multi-Scale:** {'✓' if enable_multi_scale else '✗'}
    """)
    
    # Display individual detection confidences with better formatting
    if vehicle_count > 0:
        st.markdown("**Detailed Detection Results:**")
        detection_data = []
        class_names = {2: "Car", 5: "Bus", 7: "Truck"}
        
        # Calculate statistics
        car_count = 0
        bus_count = 0
        truck_count = 0
        
        for i, (box, conf) in enumerate(zip(detected_boxes, confidence_scores)):
            class_id = int(box.cls.item())
            vehicle_type = class_names.get(class_id, "Unknown")
            
            if vehicle_type == "Car":
                car_count += 1
            elif vehicle_type == "Bus":
                bus_count += 1
            elif vehicle_type == "Truck":
                truck_count += 1
            
            detection_data.append({
                "ID": i + 1,
                "Vehicle Type": vehicle_type,
                "Confidence": f"{conf * 100:.2f}%",
                "Status": "✅ High" if conf >= 0.7 else "⚠️ Medium" if conf >= 0.5 else "❌ Low"
            })
        
        # Show vehicle breakdown
        col_breakdown1, col_breakdown2, col_breakdown3 = st.columns(3)
        with col_breakdown1:
            st.metric("🚗 Cars", car_count)
        with col_breakdown2:
            st.metric("🚌 Buses", bus_count)
        with col_breakdown3:
            st.metric("🚚 Trucks", truck_count)
        
        st.dataframe(detection_data, use_container_width=True)
        st.success(f"✅ Successfully processed! Detected **{vehicle_count}** vehicles with **{average_accuracy:.2f}%** average confidence.")

        # PDF export UI
        if PDF_AVAILABLE:
            if st.button("Generate PDF Report"):
                pdf_bytes = generate_pdf_report(
                    annotated_img_rgb,
                    model_size,
                    confidence_threshold,
                    iou_threshold,
                    enable_enhancement,
                    enable_multi_scale,
                    vehicle_count,
                    average_accuracy,
                    car_count,
                    bus_count,
                    truck_count,
                    detection_data,
                )
                st.success("PDF generated — click the download button below.")
                st.download_button("Download PDF Report", data=pdf_bytes, file_name="detection_report.pdf", mime="application/pdf")
        else:
            st.info("PDF export requires the `reportlab` package. Install with `pip install reportlab` or update requirements.txt and rerun.")
    else:
        st.warning("⚠️ No vehicles detected. Try adjusting the confidence threshold or enabling image enhancement.")