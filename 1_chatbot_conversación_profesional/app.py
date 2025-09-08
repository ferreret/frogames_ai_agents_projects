import os
import json
import chromadb
from dotenv import load_dotenv
from openai import OpenAI
import gradio as gr
import requests

load_dotenv(override=True)

# --- Funciones de herramientas y Pushover (sin cambios) ---
def push(text):
    requests.post(
        "https://api.pushover.net/1/messages.json",
        data={
            "token": os.getenv("PUSHOVER_TOKEN"),
            "user": os.getenv("PUSHOVER_USER"),
            "message": text,
        }
    )

def record_user_details(email, name="Nombre no indicado", notes="no proporcionadas"):
    push(f"Registrando {name} con email {email} y notas {notes}")
    return {"recorded": "ok"}

def record_unknown_question(question):
    push(f"Registrando {question}")
    return {"recorded": "ok"}

record_user_details_json = {
    "name": "record_user_details",
    "description": "Utiliza esta herramienta para registrar que un usuario está interesado en estar en contacto y proporcionó una dirección de correo electrónico.",
    "parameters": {
        "type": "object",
        "properties": {
            "email": {"type": "string", "description": "La dirección de email del usuario"},
            "name": {"type": "string", "description": "El nombre del usuario, si se indica"},
            "notes": {"type": "string", "description": "¿Alguna información adicional sobre la conversación que valga la pena registrar para dar contexto?"}
        },
        "required": ["email"],
        "additionalProperties": False
    }
}

record_unknown_question_json = {
    "name": "record_unknown_question",
    "description": "Utiliza siempre esta herramienta para registrar cualquier pregunta que no haya podido responder porque no se sabía la respuesta.",
    "parameters": {
        "type": "object",
        "properties": {
            "question": {"type": "string", "description": "La pregunta no sabe responderse"}
        },
        "required": ["question"],
        "additionalProperties": False
    }
}

tools = [{"type": "function", "function": record_user_details_json},
         {"type": "function", "function": record_unknown_question_json}]


class Me:
    def __init__(self):
        self.openai = OpenAI()
        self.name = "Alex García López"  # Nombre extraído del CV

        # --- Configuración del RAG con ChromaDB ---
        script_dir = os.path.dirname(os.path.abspath(__file__))
        db_path = os.path.join(script_dir, "chroma_db")
        collection_name = "professional_conversation"

        print(f"Conectando a la base de datos en: {db_path}")
        self.chroma_client = chromadb.PersistentClient(path=db_path)
        self.collection = self.chroma_client.get_collection(name=collection_name)
        print("Conexión a ChromaDB establecida.")
        # --- Fin de la configuración del RAG ---

    def handle_tool_call(self, tool_calls):
        results = []
        for tool_call in tool_calls:
            tool_name = tool_call.function.name
            arguments = json.loads(tool_call.function.arguments)
            print(f"Tool called: {tool_name}", flush=True)
            tool = globals().get(tool_name)
            result = tool(**arguments) if tool else {}
            results.append({"role": "tool", "content": json.dumps(result), "tool_call_id": tool_call.id})
        return results

    def system_prompt(self):
        return f"""Actúas como {self.name}. Respondes preguntas en tu sitio web, en particular preguntas relacionadas con tu trayectoria profesional, antecedentes, habilidades y experiencia.
            Tu responsabilidad es representarte a ti mismo en las interacciones del sitio web con la mayor fidelidad posible.
            Se te proporcionará contexto de tu currículum para responder a las preguntas del usuario. Basa tus respuestas en este contexto.
            Muestra un tono profesional y atractivo, como si hablaras con un cliente potencial o un futuro empleador que haya visitado el sitio web.
            Si no sabes la respuesta a alguna pregunta basándote en el contexto proporcionado, usa la herramienta 'record_unknown_question' para registrar la pregunta que no pudiste responder.
            Si el usuario participa en una conversación, intenta que se ponga en contacto por correo electrónico; pídele su correo electrónico y regístralo con la herramienta 'record_user_details'."""

    def chat(self, message, history):
        # 1. Recuperar contexto de ChromaDB
        print(f"Buscando en ChromaDB por: '{message}'")
        query_results = self.collection.query(
            query_texts=[message],
            n_results=5
        )

        retrieved_docs = query_results['documents'][0] # pyright: ignore
        context = "\n\n".join(retrieved_docs)
        print("Contexto recuperado.")

        # 2. Construir el prompt con el contexto recuperado
        user_prompt = f"""Basándote en el siguiente contexto de mi currículum, responde a mi pregunta.

        Contexto:
        ---
        {context}
        ---

        Pregunta: {message}
        """

        messages = [{"role": "system", "content": self.system_prompt()}] + history + [{"role": "user", "content": user_prompt}]

        # 3. Llamar al LLM y manejar las llamadas a herramientas
        done = False
        while not done:
            response = self.openai.chat.completions.create(model="gpt-4o-mini", messages=messages, tools=tools)
            if response.choices[0].finish_reason == "tool_calls":
                message_response = response.choices[0].message
                tool_calls = message_response.tool_calls
                results = self.handle_tool_call(tool_calls)
                messages.append(message_response)
                messages.extend(results)
            else:
                done = True

        return response.choices[0].message.content

if __name__ == "__main__":
    me = Me()
    gr.ChatInterface(
        me.chat,
        title="Chat con Alex García López",
        description="Hola, soy Alex. Pregúntame sobre mi experiencia, habilidades o proyectos.",
        type="messages"
    ).launch()
