from flask import Flask, render_template, request, send_file
import ollama
import json
import os
import tempfile
import re
import base64
import fitz

app = Flask(__name__)

def parse_pages(pages_str):
    if not pages_str:
        return None
    pages = set()
    for part in pages_str.split(','):
        part = part.strip()
        if '-' in part:
            start, end = map(int, part.split('-'))
            pages.update(range(start, end + 1))
        else:
            pages.add(int(part))
    return sorted(list(pages))

def extract_images_from_file(file_stream, filename, pages=None):
    """Return images_list where images_list contains dicts with page,name,data(base64)"""
    if filename.endswith(".pdf"):
        pdf_bytes = file_stream.read()
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        images_list = []
        for page_num in range(len(doc)):
            if pages and (page_num + 1) not in pages:
                continue
            page = doc[page_num]
            image_list = page.get_images(full=True)
            for img_index, img in enumerate(image_list):
                xref = img[0]
                try:
                    base_image = doc.extract_image(xref)
                    image_bytes = base_image["image"]
                    b64 = base64.b64encode(image_bytes).decode("utf-8")
                    images_list.append({
                        "page": page_num + 1,
                        "index": img_index + 1,
                        "name": f"Image_{page_num+1}_{img_index+1}",
                        "data": b64,
                    })
                except Exception:
                    pass
        return images_list
    else:
        return []

# Small model used only for classification/wrapping
MODEL = "qwen2.5:0.5b"


def segment_text_python(text):
    """
    Surgically splits text into blocks. 
    Groups consecutive point-wise items into a single block.
    """
    # 1. Clean up and split by raw lines
    lines = [l.strip() for l in text.split('\n') if l.strip()]
    
    final_blocks = []
    current_list = []
    
    for line in lines:
        # Check if line starts with a marker: "1.", "•", "-", "*"
        if re.match(r'^([0-9]+\.|[•\-\*])', line):
            current_list.append(line)
        else:
            if current_list:
                final_blocks.append("\n".join(current_list))
                current_list = []
            
            # For non-list lines, split by sentences and image tags
            # (?<=\.\s) matches after a full stop and space
            # (?=\[Image) matches before an image opening bracket
            parts = re.split(r'((?<=\.\s)|(?=\[Image))', line)
            for p in parts:
                if p and p.strip():
                    final_blocks.append(p.strip())
                    
    if current_list:
        final_blocks.append("\n".join(current_list))
        
    return [b for b in final_blocks if b]


def classify_block_ai(block_text):
    """
    Uses AI ONLY to categorize the block.
    Python handles all text manipulation (verbatim preservation).
    """
    prompt = f"""
Return JSON: {{"type": "text" | "formula" | "image"}}

Rules:
1. "formula" if it's strictly a math/physics equation (e.g. E=mc^2).
2. "image" if it is [Image...].
3. "text" for everything else.

Input: {block_text}
Output:
"""
    try:
        response = ollama.generate(model=MODEL, prompt=prompt, format="json", options={"temperature": 0})
        data = json.loads(response.get("response", ""))
        type_ = data.get("type", "text")
    except:
        type_ = "text"

    # --- PYTHON DRIVEN WRAPPING (100% Fidelity) ---
    text = block_text
    
    # 1. Force 'text' for list items
    if re.match(r'^([0-9]+\.|[•\-\*])', block_text.strip()):
        type_ = "text"

    # 2. Formula block wrapping
    if type_ == "formula":
        # Only wrap if it actually looks like math (contains =, +, -, *, /, or ^)
        if re.search(r'[=+\-*/\^]', text):
            if "$$" not in text:
                text = f"$${text.strip()}$$"
        else:
            type_ = "text" # Fallback if AI miscategorized plain text
            
    # 3. Inline formula wrapping for 'text' blocks
    # Only wrap simple assignments like a=b or symbols x, y if not already wrapped
    elif type_ == "text":
        # Look for patterns like E=mc^2 or a=b (letters/numbers mixed with math ops and =)
        # But only if they aren't already in $...$
        def wrap_math(match):
            m = match.group(0)
            if m.startswith('$') or m.endswith('$'): return m
            return f"${m}$"
        
        # This regex looks for simple equations: velocity=d/t, F=ma, etc.
        # It's conservative to avoid wrapping normal words.
        text = re.sub(r'(?<!\$)\b([a-zA-Z]=\s*[a-zA-Z0-9\^/_+\-*]+|[a-zA-Z0-9\^/_+\-*]+=[a-zA-Z0-9\^/_+\-*]+)\b(?!\$)', wrap_math, text)

    return {"type": type_, "text": text}


def convert_text_to_json(text):
    """
    Hybrid approach: Python splits, AI classifies.
    """
    raw_blocks = segment_text_python(text)
    content = []
    
    for i, block in enumerate(raw_blocks):
        classified = classify_block_ai(block)
        content.append({
            "id": i + 1,
            "type": classified.get("type", "text"),
            "text": classified.get("text", block) # Use original block if AI mangled it
        })
        
    return {"content": content}


def _process_conversion(req):
    text_input = req.form.get("text_input", "")
    file = req.files.get("file_input")
    
    if file:
        if file.filename.endswith(".txt"):
            text_input = file.read().decode("utf-8")
        elif file.filename.endswith(".pdf"):
            pages_str = req.form.get("pages_input", "")
            pages = parse_pages(pages_str)
            images = extract_images_from_file(file, file.filename, pages)
            
            content = []
            for i, img in enumerate(images):
                content.append({
                    "id": i + 1,
                    "type": "image",
                    "text": img["name"],
                    "data": img["data"],
                    "page": img["page"]
                })
            return {"content": content}

    if not text_input:
        return None
    return convert_text_to_json(text_input)


@app.route("/", methods=["GET", "POST"])
def index():
    json_result = None
    if request.method == "POST":
        processed = _process_conversion(request)
        if processed is not None:
            json_result = json.dumps(processed, indent=4, ensure_ascii=False)
    return render_template("index.html", json_result=json_result)


@app.route("/images", methods=["GET", "POST"])
def image_processing():
    json_result = None
    if request.method == "POST":
        processed = _process_conversion(request)
        if processed is not None:
            json_result = json.dumps(processed, indent=4, ensure_ascii=False)
    return render_template("image_processing.html", json_result=json_result)


@app.route("/api/convert", methods=["POST", "OPTIONS"])
def api_convert():
    if request.method == "OPTIONS":
        return ('', 200, {
            'Access-Control-Allow-Origin': '*',
            'Access-Control-Allow-Methods': 'POST, OPTIONS',
            'Access-Control-Allow-Headers': 'Content-Type'
        })

    try:
        processed = _process_conversion(request)
        if processed is None:
            return {"error": "No input provided"}, 400
        return processed
    except Exception as e:
        return {"error": f"Internal Server Error: {str(e)}"}, 500


@app.route("/download", methods=["POST"])
def download():
    json_data = request.form.get("json_data")
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".json")
    tmp.write(json_data.encode("utf-8"))
    tmp.close()
    return send_file(tmp.name, as_attachment=True, download_name="output.json")


if __name__ == "__main__":
    app.run(debug=True, port=8080)