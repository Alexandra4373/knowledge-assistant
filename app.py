import gradio as gr

from src.chatbot import ChatBot, ChatError


def respond(message, history):
    bot = ChatBot()
    bot.load_history(history)
    try:
        return bot.send(message)
    except ChatError as e:
        raise gr.Error(str(e))


demo = gr.ChatInterface(
    fn=respond,
    title="Personal Knowledge & Learning Assistant",
    description="Chat with Gemini. Document upload is coming soon.",
)

if __name__ == "__main__":
    demo.launch()
