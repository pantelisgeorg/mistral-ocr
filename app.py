import streamlit as st
import base64
import tempfile
import os
from mistralai.client import Mistral
from PIL import Image
import io
from mistralai.client.models import DocumentURLChunk, ImageURLChunk
from mistralai.client.models import OCRResponse
from dotenv import find_dotenv, load_dotenv
from google import genai
from google.genai import types
import requests

# Load environment variables (MISTRAL_API_KEY, GOOGLE_API_KEY) if a .env exists
load_dotenv(find_dotenv())

# Module-level keys, seeded from the environment and overridable via the sidebar
api_key = os.environ.get("MISTRAL_API_KEY", "")
google_api_key = os.environ.get("GOOGLE_API_KEY", "")

# Chat-model configuration
GOOGLE_PROVIDER = "Google Gemini"
OLLAMA_PROVIDER = "Ollama (local)"

# Curated Google models the chat backend can use. Availability still depends on
# the API key / region; unavailable picks surface as an error at call time.
GEMINI_MODELS = [
    "gemini-2.0-flash",
    "gemini-1.5-flash",
    "gemini-1.5-pro",
    "gemma-3-27b-it",
]

DEFAULT_OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")


def initialize_mistral_client(api_key):
    """Create a Mistral client from an API key, returning None on failure."""
    if not api_key:
        return None
    try:
        return Mistral(api_key=api_key)
    except Exception as e:
        st.sidebar.error(f"❌ Failed to initialize Mistral client: {str(e)}")
        return None


def test_google_api(google_api_key):
    """Validate a Google API key by configuring the client.

    Returns a (is_valid, message) tuple.
    """
    if not google_api_key:
        return False, "No API key provided"
    try:
        client = genai.Client(api_key=google_api_key)
        # Listing models is a cheap call that fails fast on a bad key.
        next(iter(client.models.list()), None)
        return True, "connected successfully"
    except Exception as e:
        return False, str(e)


def list_ollama_models(host=DEFAULT_OLLAMA_HOST):
    """Return the names of models installed on a local Ollama server.

    Returns a (models, error) tuple — models is a list of name strings (empty on
    failure) and error is None on success or a short message otherwise.
    """
    try:
        resp = requests.get(f"{host.rstrip('/')}/api/tags", timeout=5)
        resp.raise_for_status()
        models = [m["name"] for m in resp.json().get("models", [])]
        return models, None
    except Exception as e:
        return [], str(e)


def upload_pdf(client, content, filename):
    """Make a PDF available to the OCR API and return a document_url.

    Prefers Mistral's files upload + signed URL (best for large PDFs). If the
    files API is unavailable (e.g. it returns 404 "No file matches the given
    query"), falls back to sending the PDF inline as a base64 data URI, which
    Mistral OCR also accepts.
    """
    if client is None:
        raise ValueError("Mistral client is not initialized")

    try:
        file_upload = client.files.upload(
            file={"file_name": filename, "content": content},
            purpose="ocr",
        )
        return client.files.get_signed_url(file_id=file_upload.id).url
    except Exception as upload_error:
        # Files API unavailable — inline the PDF as a base64 data URI instead.
        print(f"Files API upload failed ({upload_error}); falling back to base64 data URI")
        try:
            encoded = base64.b64encode(content).decode()
            return f"data:application/pdf;base64,{encoded}"
        except Exception as e:
            raise ValueError(f"Error uploading PDF: {str(e)}")


def replace_images_in_markdown(markdown_str: str, images_dict: dict) -> str:
    """Replace image placeholders with base64 encoded images in markdown."""
    for img_name, base64_str in images_dict.items():
        markdown_str = markdown_str.replace(
            f"![{img_name}]({img_name})", f"![{img_name}]({base64_str})"
        )
    return markdown_str


def get_combined_markdown(ocr_response: OCRResponse) -> str:
    """Combine markdown from all pages with their respective images."""
    markdowns: list[str] = []
    for page in ocr_response.pages:
        image_data = {}
        for img in page.images:
            image_data[img.id] = img.image_base64
        markdowns.append(replace_images_in_markdown(page.markdown, image_data))

    return "\n\n".join(markdowns)


def process_ocr(client, document_source):
    """Process document with OCR API based on source type"""
    if client is None:
        raise ValueError("Mistral client is not initialized")

    if document_source["type"] == "document_url":
        return client.ocr.process(
            document=DocumentURLChunk(document_url=document_source["document_url"]),
            model="mistral-ocr-latest",
            include_image_base64=True
        )
    elif document_source["type"] == "image_url":
        return client.ocr.process(
            document=ImageURLChunk(image_url=document_source["image_url"]),
            model="mistral-ocr-latest",
            include_image_base64=True
        )
    else:
        raise ValueError(f"Unsupported document source type: {document_source['type']}")


def display_pdf(pdf_path):
    """Render a PDF inline in the Streamlit app via an embedded iframe."""
    with open(pdf_path, "rb") as f:
        base64_pdf = base64.b64encode(f.read()).decode("utf-8")
    pdf_display = (
        f'<iframe src="data:application/pdf;base64,{base64_pdf}" '
        f'width="100%" height="600" type="application/pdf"></iframe>'
    )
    st.markdown(pdf_display, unsafe_allow_html=True)


def _generate_gemini(prompt, model_name):
    """Generate a response with a Google Gemini/Gemma model."""
    client = genai.Client(api_key=google_api_key)

    config_kwargs = {
        "temperature": 0.4,
        "top_p": 0.8,
        "top_k": 40,
        "max_output_tokens": 2048,
    }

    # Gemini accepts explicit safety settings; some Gemma endpoints reject them,
    # so only attach them for gemini-* models.
    if model_name.startswith("gemini"):
        config_kwargs["safety_settings"] = [
            types.SafetySetting(category="HARM_CATEGORY_HARASSMENT", threshold="BLOCK_ONLY_HIGH"),
            types.SafetySetting(category="HARM_CATEGORY_HATE_SPEECH", threshold="BLOCK_ONLY_HIGH"),
            types.SafetySetting(category="HARM_CATEGORY_SEXUALLY_EXPLICIT", threshold="BLOCK_ONLY_HIGH"),
            types.SafetySetting(category="HARM_CATEGORY_DANGEROUS_CONTENT", threshold="BLOCK_ONLY_HIGH"),
        ]

    response = client.models.generate_content(
        model=model_name,
        contents=prompt,
        config=types.GenerateContentConfig(**config_kwargs),
    )
    return response.text


def _generate_ollama(prompt, model_name, host):
    """Generate a response with a local Ollama model."""
    host = (host or DEFAULT_OLLAMA_HOST).rstrip("/")
    resp = requests.post(
        f"{host}/api/generate",
        json={
            "model": model_name,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0.4, "top_p": 0.8, "top_k": 40},
        },
        timeout=300,
    )
    resp.raise_for_status()
    return resp.json().get("response", "")


def generate_response(context, query, provider=GOOGLE_PROVIDER, model_name=None, ollama_host=None):
    """Generate an answer to a query grounded in the document context.

    Routes to Google Gemini/Gemma or a local Ollama model based on provider.
    """
    try:
        # Check for empty context
        if not context or len(context) < 10:
            return "Error: No document content available to answer your question."

        # Create a prompt with the document content and query
        prompt = f"""I have a document with the following content:

{context}

Based on this document, please answer the following question:
{query}

If you can find information related to the query in the document, please answer based on that information.
If the document doesn't specifically mention the exact information asked, please try to infer from related content or clearly state that the specific information isn't available in the document.
"""

        # Print for debugging
        print(f"Sending prompt with {len(context)} characters of context to {provider}/{model_name}")
        print(f"First 500 chars of context: {context[:500]}...")

        if provider == OLLAMA_PROVIDER:
            return _generate_ollama(prompt, model_name, ollama_host)
        return _generate_gemini(prompt, model_name or GEMINI_MODELS[0])

    except Exception as e:
        print(f"Error generating response: {str(e)}")
        import traceback
        print(traceback.format_exc())
        return f"Error generating response: {str(e)}"


def main():
    global api_key, google_api_key

    st.set_page_config(page_title="Document OCR & Chat", layout="wide")

    # Sidebar: Authentication for API keys
    with st.sidebar:
        st.header("Settings")

        # Seed keys from the environment once per session
        if "mistral_key" not in st.session_state:
            st.session_state.mistral_key = os.environ.get("MISTRAL_API_KEY", "")
        if "google_key" not in st.session_state:
            st.session_state.google_key = os.environ.get("GOOGLE_API_KEY", "")

        # API key inputs — collapse to a compact status once a key is entered
        api_key_tab1, api_key_tab2 = st.tabs(["Mistral API", "Google API"])

        with api_key_tab1:
            if st.session_state.mistral_key:
                st.success("✅ Mistral API key set")
                if st.button("Change key", key="change_mistral"):
                    st.session_state.mistral_key = ""
                    st.rerun()
            else:
                entered = st.text_input("Mistral API Key", type="password")
                if entered:
                    st.session_state.mistral_key = entered
                    st.rerun()

        with api_key_tab2:
            if st.session_state.google_key:
                st.success("✅ Google API key set")
                if st.button("Change key", key="change_google"):
                    st.session_state.google_key = ""
                    st.rerun()
            else:
                entered = st.text_input(
                    "Google API Key",
                    type="password",
                    help="API key for Google Gemini to use for response generation",
                )
                if entered:
                    st.session_state.google_key = entered
                    st.rerun()

        # Expose keys to the rest of the app (and downstream env-based SDKs)
        api_key = st.session_state.mistral_key
        google_api_key = st.session_state.google_key
        if api_key:
            os.environ["MISTRAL_API_KEY"] = api_key
        if google_api_key:
            os.environ["GOOGLE_API_KEY"] = google_api_key

        # Initialize Mistral client with the API key
        mistral_client = None
        if api_key:
            mistral_client = initialize_mistral_client(api_key)
            if mistral_client:
                st.sidebar.success("✅ Mistral API connected successfully")

        # Google API key validation
        if google_api_key:
            is_valid, message = test_google_api(google_api_key)
            if is_valid:
                st.sidebar.success(f"✅ Google API {message}")
            else:
                st.sidebar.error(f"❌ Google API: {message}")
                google_api_key = None

        # Chat model selection
        st.subheader("Chat Model")
        provider = st.selectbox("Provider", [GOOGLE_PROVIDER, OLLAMA_PROVIDER])

        selected_model = None
        ollama_host = DEFAULT_OLLAMA_HOST

        if provider == GOOGLE_PROVIDER:
            selected_model = st.selectbox("Model", GEMINI_MODELS)
        else:
            ollama_host = st.text_input("Ollama host", value=DEFAULT_OLLAMA_HOST)
            ollama_models, ollama_error = list_ollama_models(ollama_host)
            if ollama_models:
                selected_model = st.selectbox("Model", ollama_models)
            else:
                st.warning(
                    "⚠️ No Ollama models found. Make sure Ollama is running "
                    f"(`ollama serve`) and a model is pulled (`ollama pull llama3`)."
                    + (f"\n\n{ollama_error}" if ollama_error else "")
                )

        # Display warnings for missing API keys
        if not api_key or mistral_client is None:
            st.sidebar.warning("⚠️ Valid Mistral API key required for document processing")

        if provider == GOOGLE_PROVIDER and not google_api_key:
            st.sidebar.warning("⚠️ Google API key required for chat functionality")

        # Initialize session state
        if "messages" not in st.session_state:
            st.session_state.messages = []

        if "document_content" not in st.session_state:
            st.session_state.document_content = ""

        if "document_loaded" not in st.session_state:
            st.session_state.document_loaded = False

        # Document upload section
        st.subheader("Document Upload")

        # Only show document upload if Mistral client is initialized
        if mistral_client:
            input_method = st.radio("Select Input Type:", ["PDF Upload", "Image Upload", "URL"])

            document_source = None

            if input_method == "URL":
                url = st.text_input("Document URL:")
                if url and st.button("Load Document from URL"):
                    document_source = {
                        "type": "document_url",
                        "document_url": url
                    }

            elif input_method == "PDF Upload":
                uploaded_file = st.file_uploader("Choose PDF file", type=["pdf"])
                if uploaded_file and st.button("Process PDF"):
                    content = uploaded_file.read()

                    # Save the uploaded PDF temporarily for display purposes
                    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                        tmp.write(content)
                        pdf_path = tmp.name

                    try:
                        # Prepare document source for OCR processing
                        document_source = {
                            "type": "document_url",
                            "document_url": upload_pdf(mistral_client, content, uploaded_file.name)
                        }

                        # Display the uploaded PDF
                        st.header("Uploaded PDF")
                        display_pdf(pdf_path)
                    except Exception as e:
                        st.error(f"Error processing PDF: {str(e)}")
                    finally:
                        # Clean up the temporary file
                        if os.path.exists(pdf_path):
                            os.unlink(pdf_path)

            elif input_method == "Image Upload":
                uploaded_image = st.file_uploader("Choose Image file", type=["png", "jpg", "jpeg"])
                if uploaded_image and st.button("Process Image"):
                    try:
                        # Display the uploaded image
                        image = Image.open(uploaded_image)
                        st.image(image, caption="Uploaded Image", use_column_width=True)

                        # Convert image to base64
                        buffered = io.BytesIO()
                        image.save(buffered, format="PNG")
                        img_str = base64.b64encode(buffered.getvalue()).decode()

                        # Prepare document source for OCR processing
                        document_source = {
                            "type": "image_url",
                            "image_url": f"data:image/png;base64,{img_str}"
                        }
                    except Exception as e:
                        st.error(f"Error processing image: {str(e)}")

            # Process document if source is provided
            if document_source:
                with st.spinner("Processing document..."):
                    try:
                        ocr_response = process_ocr(mistral_client, document_source)

                        if ocr_response and ocr_response.pages:
                            # Extract all text without page markers for clean content
                            raw_content = []

                            for page in ocr_response.pages:
                                page_content = page.markdown.strip()
                                if page_content:  # Only add non-empty pages
                                    raw_content.append(page_content)

                            # Join all content into one clean string for the model
                            final_content = "\n\n".join(raw_content)

                            # Also create a display version with page numbers for the UI
                            display_content = []
                            for i, page in enumerate(ocr_response.pages):
                                page_content = page.markdown.strip()
                                if page_content:
                                    display_content.append(f"Page {i+1}:\n{page_content}")

                            display_formatted = "\n\n----------\n\n".join(display_content)

                            # Store both versions
                            st.session_state.document_content = final_content  # Clean version for the model
                            st.session_state.display_content = display_formatted  # Formatted version for display
                            st.session_state.document_loaded = True

                            # Show success information about extracted content
                            st.success(f"Document processed successfully! Extracted {len(final_content)} characters from {len(raw_content)} pages.")
                        else:
                            st.warning("No content extracted from document.")

                    except Exception as e:
                        st.error(f"Processing error: {str(e)}")

    # Main area: Display chat interface
    st.title("Document OCR & Chat")

    # Document preview area
    if "document_loaded" in st.session_state and st.session_state.document_loaded:
        with st.expander("Document Content", expanded=False):
            rendered_md = st.session_state.get("display_content", st.session_state.document_content)
            raw_md = st.session_state.document_content

            rendered_tab, raw_tab = st.tabs(["Rendered", "Raw markdown (copyable)"])
            with rendered_tab:
                # Pretty HTML view. Note: copying from here yields the rendered
                # table, not the markdown source — use the Raw tab to copy tables.
                st.markdown(rendered_md)
            with raw_tab:
                # st.code preserves the pipe-table markdown exactly and ships
                # with a one-click copy button in its top-right corner.
                st.code(raw_md, language="markdown")
                st.download_button(
                    "Download markdown",
                    data=raw_md,
                    file_name="ocr_output.md",
                    mime="text/markdown",
                )

        # Chat interface
        st.subheader("Chat with your document")

        # Display chat messages
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

        # Input for user query
        if prompt := st.chat_input("Ask a question about your document..."):
            # Check the selected chat backend is ready
            if provider == GOOGLE_PROVIDER and not google_api_key:
                st.error("Google API key is required for generating responses. Please add it in the sidebar settings.")
            elif provider == OLLAMA_PROVIDER and not selected_model:
                st.error("No Ollama model available. Start Ollama and pull a model, then reselect it in the sidebar.")
            else:
                # Add user message to chat history
                st.session_state.messages.append({"role": "user", "content": prompt})

                # Display user message
                with st.chat_message("user"):
                    st.markdown(prompt)

                # Show thinking spinner
                with st.chat_message("assistant"):
                    with st.spinner("Thinking..."):
                        # Get document content from session state
                        document_content = st.session_state.document_content

                        # Generate response with the selected provider/model
                        response = generate_response(
                            document_content, prompt,
                            provider=provider,
                            model_name=selected_model,
                            ollama_host=ollama_host,
                        )

                        # Display response
                        st.markdown(response)

                # Add assistant message to chat history
                st.session_state.messages.append({"role": "assistant", "content": response})
    else:
        # Show a welcome message if no document is loaded
        st.info("👈 Please upload a document using the sidebar to start chatting.")


if __name__ == "__main__":
    main()
