from groq import Groq
from PIL import Image
import os
import io
import base64


def configure_vision_model(api_key: str = None):
    key = api_key or os.getenv("GROQ_API_KEY")
    if not key:
        raise ValueError("GROQ_API_KEY not found. Set it in .env or pass it directly.")
    return Groq(api_key=key)


def _image_to_base64(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image_format = image.format or "JPEG"
    image.save(buffer, format=image_format)
    return base64.b64encode(buffer.getvalue()).decode()


def analyze_image(image: Image.Image, client=None) -> str:
    if client is None:
        client = configure_vision_model()

    image_b64 = _image_to_base64(image)
    mime_type = f"image/{image.format.lower() if image.format else 'jpeg'}"

    prompt = """Analyze this product image in detail. Extract and return the following attributes
in a structured format:

1. **Product Category**: (e.g., laptop, sneakers, headphones, smartphone, camera)
2. **Brand**: (if visible or identifiable)
3. **Color(s)**: (primary and accent colors)
4. **Material**: (e.g., metal, leather, fabric, plastic)
5. **Key Specifications**: (any visible specs, model numbers, features)
6. **Style/Design**: (modern, retro, sporty, elegant, etc.)
7. **Condition**: (new, used, etc.)
8. **Notable Features**: (any standout visual features)
9. **Estimated Price Range**: (based on visual assessment)
10. **Detailed Description**: A 2-3 sentence description of what you see.

Be as specific and detailed as possible. If you cannot determine something, say "Not identifiable"."""

    try:
        response = client.chat.completions.create(
            model="meta-llama/llama-4-scout-17b-16e-instruct",
            messages=[{
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{image_b64}"}},
                ],
            }],
        )
        return response.choices[0].message.content
    except Exception as e:
        return f"Error analyzing image: {str(e)}"


def extract_image_description(image_bytes: bytes, client=None) -> str:
    image = Image.open(io.BytesIO(image_bytes))
    return analyze_image(image, client)
