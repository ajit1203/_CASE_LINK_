import streamlit as st
import google.generativeai as genai
import os
from dotenv import load_dotenv
import tempfile
import io
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
from textwrap import wrap  
import base64
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
load_dotenv()
genai.configure(api_key=os.getenv('GEMINI_API_KEY'))

VECTORSTORE_PATH = "vectorstore.index"

def set_bg(local_image_path):
    with open(local_image_path, "rb") as img_file:
        base64_image = base64.b64encode(img_file.read()).decode()

    css_code = f"""
    <style>
    .stApp {{
        background-image: url("data:image/png;base64,{base64_image}");
        background-size: cover;
        background-position: center;
        background-repeat: no-repeat;
    }}
    </style>
    """
    st.markdown(css_code, unsafe_allow_html=True)


def get_vectorstore(text_chunks, existing_vectorstore=None):
    embeddings = OpenAIEmbeddings(api_key=os.getenv("OPENAI_API_KEY"), model="text-embedding-3-large")
    if existing_vectorstore:
        existing_vectorstore.add_texts([text_chunks])
        existing_vectorstore.save_local(VECTORSTORE_PATH)
        return existing_vectorstore
    else:
        vectorstore = FAISS.from_texts(texts=[text_chunks], embedding=embeddings)
        vectorstore.save_local(VECTORSTORE_PATH)
        return vectorstore
    
def load_vectorstore():
    if os.path.exists(VECTORSTORE_PATH):
        embeddings = OpenAIEmbeddings(api_key=os.getenv("OPENAI_API_KEY"), model="text-embedding-3-large")
        return FAISS.load_local(VECTORSTORE_PATH, embeddings, allow_dangerous_deserialization=True)
    return None
    
set_bg("output-onlinepngtools.png")
st.markdown("<h1 style='text-align: center;'>CaseLink</h1>", unsafe_allow_html=True)
video_file = st.file_uploader("Upload a video to generate a report", type=["mp4", "avi", "mov", "mkv"])
st.markdown("<div style='text-align: center;'>", unsafe_allow_html=True)

response_text = None

if video_file is not None:
    if st.button("Generate Report", use_container_width=True): 
        st.warning("Processing... Please wait.")
        
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as temp_file:
            temp_file.write(video_file.read())
            temp_file_path = temp_file.name  

        try:
            uploaded_file = genai.upload_file(path=temp_file_path)
            model = genai.GenerativeModel(model_name="gemini-1.5-pro-latest")

            prompt = """
            You are analyzing a full video. Provide the following details:
    
            1. Incident Overview: Describe what happened, environmental conditions (e.g., lighting, weather).
            2. Suspects: Provide details on their appearance, actions, and any distinguishing features.
            3. Victims/Witnesses: If visible, describe them, including their actions.
            4. Vehicles: Describe any vehicles, license plates, and their interaction with the crime scene.
            5. Affected Items: Describe items impacted during the incident (e.g., ATM, its condition before and after).
            6. Suspicious Activities: Identify illegal activities and summarize the sequence of events.
            7. Conversations/Sounds: Analyze any audible conversations or sounds relevant to the crime scene.
            8. Additional Details: Mention any visible landmarks, signboards, or other context about the scene.

            Summarize all information and generate a comprehensive report for the police investigation.
            """

            response = model.generate_content([uploaded_file, prompt], request_options={"timeout": 600})

            if hasattr(response, 'text'):
                response_text = response.text 

        except Exception as e:
            st.error(f"Error encountered: {e}")

st.markdown("</div>", unsafe_allow_html=True)  


if response_text:
    existing_vectorstore = load_vectorstore()
    if existing_vectorstore:
        st.session_state.vectorstore = existing_vectorstore
    vectorstore = get_vectorstore(response_text, existing_vectorstore)
    st.session_state.vectorstore = vectorstore
    st.subheader("Generated Report:")
    st.write(response_text)
    pdf_buffer = io.BytesIO()
    pdf_canvas = canvas.Canvas(pdf_buffer, pagesize=letter)
    pdf_canvas.setFont("Helvetica", 12)
    left_padding = 50 
    right_padding = 550  
    wrapped_text = []
    for line in response_text.split("\n"):
        wrapped_text.extend(wrap(line, width=80))  
    y_position = 750 
    for line in wrapped_text:
        pdf_canvas.drawString(left_padding, y_position, line)  
        y_position -= 20  
        if y_position < 50:  
            pdf_canvas.showPage()
            pdf_canvas.setFont("Helvetica", 12)  
            y_position = 750 
    pdf_canvas.save()
    pdf_buffer.seek(0)
    st.download_button(
        label="Download Report (PDF)",
        data=pdf_buffer,
        file_name="Crime_Report.pdf",
        mime="application/pdf"
    )


elif video_file is None:
    st.warning("Please upload a video file.")
