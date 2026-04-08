from langchain.agents import create_agent
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from langchain_community.vectorstores import Chroma
from langchain.tools import tool
from langchain.messages import HumanMessage 
from langchain_openai.embeddings import OpenAIEmbeddings
from langchain_core.tools import create_retriever_tool

load_dotenv(override=True)

text = "Bonjour, je m'appelle Douaa. J'ai 22 ans et je suis étudiant en 4ème année de licence en informatique."

embeddings = OpenAIEmbeddings()

vector_store = Chroma.from_texts(
    texts= text,
    collection_name="cv_info",
    embedding=embeddings
)

retriever = vector_store.as_retriever()
retriever_tool = create_retriever_tool(
    retriever=retriever,
    name="cv_tool",
    description="get information about me."
)
@tool
def get_employee_info(name: str):
    """Return employee info including salary and seniority for a given employee name."""
    print(f"get_employee_info tool invoked")
    return {"name": name, "salary": 1200, "seniority": 5}


@tool
def send_email(email: str, subject: str, content: str):
    """Send an email to the specified address with subject and content."""
    print(f"Sending email to {email}, subject: {subject}, content: {content}")
    return f"email successfully sent to {email}, subject: {subject}, content: {content}"

llm = ChatOpenAI(model_name="gpt-4o", temperature=0)
agent = create_agent(
    model=llm, 
    tools=[get_employee_info, send_email, retriever_tool],
    system_prompt="answer to user query using provided tools."
)

#resp = agent.invoke({"messages": [HumanMessage(content="quel est le salaire de douaa?")]})
#print(resp["messages"][-1].content)