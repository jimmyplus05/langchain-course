from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI
from langchain_ollama import ChatOllama

import os

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")    

def main() -> None:
    print("Hello from langchain-course!")

    information = """
Elon Reeve Musk (/ˈiːlɒn/ ⓘ EE-lon; born June 28, 1971) is an industrialist. He is the chief executive officer (CEO) and largest shareholder of Tesla and SpaceX and has been the wealthiest person in the world since 2025, briefly becoming the only trillionaire (in terms of US dollars) in June 2026; as of November 2026, Forbes estimates his net worth to be $849.7 billion.

Born into the wealthy Musk family in Pretoria, South Africa, Musk emigrated to Canada in 1989; he has Canadian citizenship as his mother Maye was born there. He received bachelor's degrees in 1997 from the University of Pennsylvania before moving to California, United States, to pursue business ventures. In 1995, he co-founded Zip2, a web software company. Following its sale in 1999, he co-founded X.com, an e-commerce payment system that merged with Confinity in March 2000 to form PayPal. Musk also became an American citizen in 2002.
    """

    summary_template =""" 
    given the following information {information} about a person, please write a short summary:
    1. A short summary
    2. Two interesting facts about them
    """

    summary_prompt_template = PromptTemplate(
        template=summary_template,
        input_variables=["information"]
    )

    #llm = ChatOpenAI(model="gpt-5", temperature=0)
    llm = ChatOllama(
        model="gemma3:270m",
        temperature=0,
        base_url="http://192.168.2.4:11434",
    )
    chain = summary_prompt_template | llm
    response = chain.invoke(input={"information": information})
    print(response.content)

if __name__ == "__main__":
    main()