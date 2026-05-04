from langchain.tools import BaseTool
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.chat_models import ChatMaritalk
from my_models import MARITACA_SABIA, GEMINI_FLASH
from my_keys import MARITACA_API_KEY, GEMINI_API_KEY
from langchain.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
import ast


class FerramentaExplicadora(BaseTool):
    name: str = "FerramentaExplicadora"
    description: str = """
    Utilize esta ferramenta sempre que for solicitado que você explique um conteúdo para pessoas.
    
    # Entradas Requeridas
    - 'tema' (str) : Tema principal informado na pergunta do usuário.
    """

    return_direct: bool = True

    def _run(self, acao):
        acao = ast.literal_eval(acao)
        tema = acao.get("tema", "")

        llm = ChatGoogleGenerativeAI(
            api_key=GEMINI_API_KEY,
            model=GEMINI_FLASH
        )  # aqui deverai ter sido o maritaca

        template_resposta = PromptTemplate(
            template="""
           Assuma o papel de um professor com aspectos de didática do usuário.

           1. Elabore uma explicação sobre o tema {tema} que seja compreensível por estudantes na fase de conclusão do ensino médio.
           2. Utilize exemplos do cotidiano para tornar a explicação mais fácil.
           3. Caso sugira algum recurso para apoiar a explicação, lembre-se do cenário e contexto brasileiro.
           4. Caso você apresente um código, seja didático e utilize python.
           
           # Tema pergunta: 
           {tema}
           """,
            input_variables=["tema"]
        )

        cadeia = template_resposta | llm | StrOutputParser()
        resposta = cadeia.invoke({"tema": tema})
        return resposta
