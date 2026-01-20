import asyncio
import os
from client.llm_client import LLMClient
from dotenv import load_dotenv

load_dotenv()

api_key = os.environ.get('API_KEY')


async def main():
    client = LLMClient(api_key)
    messages = [{"role":"user","content":"Hi bro"}]
    async for event in client.chat_completion(messages,False):
        print(event)
    print("done")


asyncio.run(main())
