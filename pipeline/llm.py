from groq import Groq
import os


def configure_llm(api_key: str = None):
    key = api_key or os.getenv("GROQ_API_KEY")
    if not key:
        raise ValueError("GROQ_API_KEY not found. Set it in .env or pass it directly.")
    return Groq(api_key=key)


def generate_answer(context: str, user_query: str, client=None) -> str:
    if client is None:
        client = configure_llm()

    prompt = f"""You are an expert AI shopping assistant. Based on the product information provided,
answer the user's question in a helpful, detailed, and engaging way.

IMPORTANT GUIDELINES:
1. Answer the user's specific question directly and thoroughly
2. Cite specific products from the context with their names and prices
3. Compare products when relevant, highlighting pros and cons
4. Suggest similar or complementary items when appropriate
5. Include purchase links for recommended products
6. Format your response in clean Markdown with headers, bullet points, and bold text
7. If the user asked about price, always mention the price prominently
8. If the user uploaded an image, reference what was found in the image analysis
9. Be conversational but informative — like a knowledgeable store associate
10. End with a brief suggestion or tip related to the query

CONTEXT:
{context}

USER QUESTION: {user_query}

Provide your response in well-formatted Markdown:"""

    try:
        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[{"role": "user", "content": prompt}],
        )
        return response.choices[0].message.content
    except Exception as e:
        return f"⚠️ Error generating response: {str(e)}\n\nPlease check your API key and try again."
