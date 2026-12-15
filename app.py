
import gradio as gr

from src.chatbot import ChatBot, ChatError


# Initialize one Gemini client when the application starts.
shared_client = ChatBot().client


def respond(message, history):
    print("Received message:", message)

    # Create a separate chatbot instance for this request.
    # Reuse the existing Gemini client.
    bot = ChatBot(client=shared_client)

    # Restore this conversation's history.
    bot.load_history(history)

    try:
        reply = bot.send(message)

        print("Gemini response received:", reply)

        return reply

    except ChatError as e:
        print("Chat error:", e)
        raise gr.Error(str(e))


demo = gr.ChatInterface(
    fn=respond,
    title="Personal Knowledge & Learning Assistant",
    description="Chat with Gemini. Document upload is coming soon.",
    concurrency_limit=1,
)


if __name__ == "__main__":
    demo.launch()
