import streamlit as st
from openai import OpenAI

def get_ai_response(prompt):
    try:
        client = OpenAI(api_key=st.secrets["give your API key here"])
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "You are a helpful college assistant chatbot."},
                {"role": "user", "content": prompt}
            ]
        )
        return response.choices[0].message.content
    except KeyError:
        return "⚠️ OpenAI API key not configured. Add it to .streamlit/secrets.toml"
    except Exception as e:
        return f"Sorry, I couldn't get a response right now. Error: {str(e)}"

        

