from src.chatbot import ChatBot, ChatError

bot = ChatBot()

while True:
    text = input("You: ")
    command = text.strip().lower()
    if command in ("quit", "exit"):
        break
    if command == "reset":
        bot.reset()
        print("Conversation cleared.")
        continue
    try:
        print("Gemini:", bot.send(text))
    except ChatError as e:
        print("Error:", e)
