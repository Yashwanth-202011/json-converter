import ollama
import json
from converter import generate_prompt

MODEL = "qwen2.5:0.5b"

def test_physics_conversion():
    physics_text = "The wavelength 'lambda' of a de-Broglie wave associated with particle of mass 'm' moving with velocity 'v' is lambda = h/mv. Another one is E = mc^2."
    prompt = generate_prompt(physics_text)
    
    print(f"Testing physics conversion with model: {MODEL}")
    try:
        response = ollama.generate(
            model=MODEL,
            prompt=prompt,
            format="json",
            options={"temperature": 0}
        )
        result = response.get("response", "").strip()
        print("--- RAW OUTPUT START ---")
        print(result)
        print("--- RAW OUTPUT END ---")
        
        parsed = json.loads(result)
        print("Successfully parsed JSON:")
        print(json.dumps(parsed, indent=2))
    except Exception as e:
        print(f"Test failed: {e}")

if __name__ == "__main__":
    test_physics_conversion()
