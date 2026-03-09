import ollama
import json

MODEL = "qwen2.5:0.5b"

def test_ollama():
    prompt = """
You are a strict JSON generator. Convert this text to JSON: "Hello world. This is a test."
Output ONLY raw JSON.
JSON structure:
{
"content": [
{
"id": 1,
"text": "..."
}
]
}
"""
    print(f"Testing model: {MODEL}")
    # Enable JSON mode
    response = ollama.generate(
        model=MODEL,
        prompt=prompt,
        format="json",
        options={"temperature": 0}
    )
    result = response.get("response", "").strip()
    
    # Cleaning logic
    if result.startswith("```"):
        if result.startswith("```json"):
            result = result[7:]
        else:
            result = result[3:]
        if result.endswith("```"):
            result = result[:-3]
        result = result.strip()

    print("--- PROCESSED OUTPUT START ---")
    print(result)
    print("--- PROCESSED OUTPUT END ---")
    
    try:
        parsed = json.loads(result)
        print("Successfully parsed as JSON")
        print(json.dumps(parsed, indent=2))
    except Exception as e:
        print(f"Failed to parse JSON: {e}")

if __name__ == "__main__":
    test_ollama()
