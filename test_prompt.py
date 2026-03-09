from converter import generate_prompt

def check_prompt():
    try:
        p = generate_prompt("Test text")
        print("Prompt generated successfully!")
        print("--- PROMPT START ---")
        print(p)
        print("--- PROMPT END ---")
    except Exception as e:
        print(f"Prompt generation FAILED: {e}")

if __name__ == "__main__":
    check_prompt()
