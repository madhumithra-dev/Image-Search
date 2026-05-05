import streamlit as st
import asyncio
import tempfile
import os
import sys
from PIL import Image

import google_lens

try:
    from streamlit_cropper import st_cropper
    HAS_CROPPER = True
except ImportError:
    HAS_CROPPER = False

st.set_page_config(page_title="Image Search", layout="wide", page_icon="🔍")

def run_lens_pipeline(image_input):
    """Run the asyncio Playwright pipeline in a fresh event loop safely."""
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        return loop.run_until_complete(google_lens.run(image_input, debug=False))
    finally:
        loop.close()

# --- Custom UI Styles ---
st.markdown("""
<style>
    .result-card {
        background-color: #1e1e24;
        border-radius: 10px;
        padding: 20px;
        margin-bottom: 20px;
        border-left: 5px solid #00C878;
    }
    .summary-card {
        background-color: #2b2b36;
        border-radius: 10px;
        padding: 20px;
        margin-bottom: 20px;
        border: 1px solid #444;
    }
</style>
""", unsafe_allow_html=True)

st.title("🔍 Image Search")
st.markdown("Easily search for faces and objects using Google Lens and get a concise AI summary.")

# Sidebar for inputs
with st.sidebar:
    st.header("Input Options")
    input_type = st.radio("Select Input Source:", ["Upload Image", "Camera", "Image URL", "Video Stream (YouTube/RTSP)"])
    st.markdown("---")
    if not HAS_CROPPER:
        st.info("💡 **Tip:** Install `streamlit-cropper` for interactive face cropping!\n\n`pip install streamlit-cropper`")

image_path_or_url = None
target_image = None

# Clear video extraction state if switching away from video mode
if input_type != "Video Stream (YouTube/RTSP)" and 'extracted_frame' in st.session_state:
    del st.session_state['extracted_frame']

# Input Handling
if input_type == "Upload Image":
    uploaded_file = st.file_uploader("Drop an image here...", type=["jpg", "jpeg", "png", "webp"])
    if uploaded_file is not None:
        target_image = Image.open(uploaded_file)

elif input_type == "Camera":
    camera_file = st.camera_input("Take a picture")
    if camera_file is not None:
        target_image = Image.open(camera_file)

elif input_type == "Image URL":
    url = st.text_input("Enter image URL:")
    if url:
        image_path_or_url = url
        st.image(url, caption="Image from URL", width=400)

elif input_type == "Video Stream (YouTube/RTSP)":
    st.markdown("### 🎥 Video Frame Extraction")
    url = st.text_input("Enter YouTube URL, RTSP link, or Video path:")
    
    col1, col2 = st.columns([1, 2])
    with col1:
        is_live = st.checkbox("Live Stream (RTSP / RTMP)?", value=False, help="Check this to grab the most recent live frame instead of seeking.")
    with col2:
        if not is_live:
            second_offset = st.number_input("Extract at second:", min_value=0, value=0, help="Seek to this second in the video before extracting.")
        else:
            second_offset = 0

    if url:
        if st.button("📸 Extract Frame", use_container_width=True):
            with st.spinner("Connecting to video source (can take a few seconds for YouTube)..."):
                try:
                    from input_handler import InputSource
                    import cv2
                    src = InputSource.from_string(url)
                    
                    if src.is_image:
                        frame = src.get_frame()
                    else:
                        cap = src.open()
                        if not cap.isOpened():
                            st.error("Failed to connect to the video source.")
                            frame = None
                        else:
                            if not is_live and second_offset > 0:
                                # Attempt seeking. Use MSEC property explicitly.
                                cap.set(cv2.CAP_PROP_POS_MSEC, second_offset * 1000)
                            
                            ret, frame = cap.read()
                            cap.release()
                            
                            if not ret:
                                st.error("Failed to grab a frame from the stream.")
                                frame = None
                                
                    if frame is not None:
                        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        st.session_state['extracted_frame'] = Image.fromarray(frame_rgb)
                        st.success("Frame extracted successfully!")
                        
                except Exception as e:
                    st.error(f"Error accessing stream: {e}")

    if 'extracted_frame' in st.session_state:
        target_image = st.session_state['extracted_frame']


# Image Cropper UI
if target_image is not None:
    if HAS_CROPPER:
        st.markdown("### ✂️ Select Region of Interest (ROI)")
        st.write("Draw a box around the face you want to search for:")
        col1, col2 = st.columns([2, 1])
        
        with col1:
            cropped_img = st_cropper(target_image, realtime_update=True, box_color='#00C878', aspect_ratio=None)
            
        with col2:
            st.write("Preview:")
            st.image(cropped_img, caption="Face Crop", width=250)
            target_image = cropped_img
    else:
        st.image(target_image, caption="Current Image", width=500)

    # Save to temp file so google_lens.py can use it
    temp_dir = tempfile.mkdtemp()
    temp_path = os.path.join(temp_dir, "input.jpg")
    target_image.convert("RGB").save(temp_path)
    image_path_or_url = temp_path

st.markdown("---")

# Execution Action
if image_path_or_url:
    col_btn, _ = st.columns([1, 2])
    with col_btn:
        search_clicked = st.button("🔎 Search with Google Lens", type="primary", use_container_width=True)
        
    if search_clicked:
        with st.spinner("🕵️‍♂️ Searching Google Lens and summarizing with AI... This usually takes 10-15 seconds."):
            try:
                output = run_lens_pipeline(image_path_or_url)
                
                if output and output.get("results"):
                    st.success("✅ Search Complete!")
                    
                    st.markdown("### 📝 AI Summary")
                    st.markdown(f'<div class="summary-card">{output.get("summary", "No summary available.")}</div>', unsafe_allow_html=True)
                    
                    st.markdown("### 🔗 Top Results")
                    for i, r in enumerate(output["results"], 1):
                        st.markdown(f"""
                        <div class="result-card">
                            <h4>{i}. {r['title']}</h4>
                            <b>Source:</b> <a href="{r['url']}" target="_blank">{r['source']}</a><br/>
                            <i>{r.get('snippet', '')}</i>
                        </div>
                        """, unsafe_allow_html=True)
                else:
                    st.warning("⚠️ No results found. Ensure the face is clearly visible and isolated.")
            except Exception as e:
                st.error(f"❌ An error occurred during search:\n\n{e}")
